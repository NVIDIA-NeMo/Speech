# SPDX-FileCopyrightText: Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright 2015 and onwards Google, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations  # necessary for lazy types evaluation

import os
import shutil
import tarfile
import tempfile
import time
import uuid
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import PurePosixPath
from typing import Callable, Generator, Optional, Set, Union

import torch
from lightning.pytorch.trainer.trainer import Trainer
from omegaconf import DictConfig, OmegaConf
from omegaconf.omegaconf import open_dict

from nemo.core import classes as nemo_classes  # to avoid circular import do not import ModelPT directly
from nemo.utils import logging, model_utils
from nemo.utils.app_state import AppState
from nemo.utils.config_utils import resolve_model_config
from nemo.utils.file_utils import robust_copy
from nemo.utils.get_rank import is_global_rank_zero
from nemo.utils.model_utils import inject_model_parallel_rank
from nemo.utils.msc_utils import import_multistorageclient, is_multistorageclient_url
from nemo.utils.tar_utils import is_safe_tar_member, safe_extract
from nemo.utils.weight_init import skip_redundant_weight_init, uses_strict_module_loader


class SaveRestoreConnector:
    """
    Connector for saving and restoring models.

    Args:
        allow_external_artifacts: Allow trusted local artifact paths during restoration.
            This runtime option is disabled by default and is not read from model configuration.
    """

    _artifact_restore_context = ContextVar("artifact_restore_context", default=None)
    _in_restore_from = ContextVar("in_restore_from", default=False)

    def __init__(self, allow_external_artifacts: bool = False) -> None:
        self._model_config_yaml = "model_config.yaml"
        self._model_weights_ckpt = "model_weights.ckpt"
        self._model_extracted_dir = None
        self._pack_nemo_file = True
        if not isinstance(allow_external_artifacts, bool):
            raise TypeError("allow_external_artifacts must be a bool")
        self._allow_external_artifacts = allow_external_artifacts

    def save_to(self, model: "nemo_classes.ModelPT", save_path: str):
        """
        Saves model instance (weights and configuration) into .nemo file.
        You can use "restore_from" method to fully restore instance from .nemo file.

        .nemo file is an archive (tar.gz) with the following:

        - model_config.yaml - model configuration in .yaml format.
          You can deserialize this into cfg argument for model's constructor
        - model_wights.ckpt - model checkpoint

        Args:
            model: ModelPT object to be saved.
            save_path: Path to .nemo file where model instance should be saved

        Returns:
            str: Path to .nemo file where model instance was saved (same as save_path argument) or None if not rank 0
                The path can be a directory if the flag `pack_nemo_file` is set to False.
        """

        if is_global_rank_zero():
            with tempfile.TemporaryDirectory() as tmpdir:
                config_yaml = os.path.join(tmpdir, self.model_config_yaml)
                model_weights = os.path.join(tmpdir, self.model_weights_ckpt)
                model.to_config_file(path2yaml_file=config_yaml)
                # update subconfigs, if there are child model, since child model can change its config
                self._update_subconfigs(model, path2yaml_file=config_yaml)
                if model.has_native_or_submodules_artifacts():
                    self._handle_artifacts(model, nemo_file_folder=tmpdir)
                    # We should not update self._cfg here - the model can still be in use
                    self._update_artifact_paths(model, path2yaml_file=config_yaml)
                self._save_state_dict_to_disk(model.state_dict(), model_weights)

                # Check if we are packing the folder into a nemo file
                if self.pack_nemo_file:
                    self._make_nemo_file_from_folder(filename=save_path, source_dir=tmpdir)
                else:
                    # Get the folder path from the save_path and move all values inside the tmpdir to the folder
                    folder_path = os.path.dirname(save_path)

                    for file in os.listdir(tmpdir):
                        shutil.move(os.path.join(tmpdir, file), folder_path)
        else:
            return

    def load_config_and_state_dict(
        self,
        calling_cls,
        restore_path: str,
        override_config_path: Optional[Union[OmegaConf, str]] = None,
        map_location: Optional[torch.device] = None,
        strict: bool = True,
        return_config: bool = False,
        trainer: Trainer = None,
        validate_access_integrity: bool = True,
    ):
        """
        Restores model instance (weights and configuration) into .nemo file

        Args:
            restore_path: path to .nemo file from which model should be instantiated
            override_config_path: path to a yaml config that will override the internal
                config file or an OmegaConf / DictConfig object representing the model config.
            map_location: Optional torch.device() to map the instantiated model to a device.
                By default (None), it will select a GPU if available, falling back to CPU otherwise.
            strict: Passed to load_state_dict. By default True
            return_config: If set to true, will return just the underlying config of the restored
                model as an OmegaConf DictConfig object without instantiating the model.

        Example:
            ```
            model = nemo.collections.asr.models.EncDecCTCModel.restore_from('asr.nemo')
            assert isinstance(model, nemo.collections.asr.models.EncDecCTCModel)
            ```

        Returns:
            An instance of type cls or its underlying config (if return_config is set).
        """
        # Get path where the command is executed - the artifacts will be "retrieved" there
        # (original .nemo behavior)
        cwd = os.getcwd()

        if map_location is None:
            if torch.cuda.is_available():
                map_location = torch.device('cuda')
            else:
                map_location = torch.device('cpu')

        app_state = AppState()
        previous_restore_state = (app_state.is_model_being_restored, app_state.nemo_file_folder)

        # Determine if we should use a pre-extracted directory
        use_extracted_dir = self.model_extracted_dir is not None and os.path.isdir(self.model_extracted_dir)

        if use_extracted_dir:
            logging.info(f"Restoration will occur within pre-extracted directory : " f"`{self.model_extracted_dir}`.")

        # Use nullcontext if we have an extracted dir, otherwise create a temp directory
        dir_context = nullcontext(self.model_extracted_dir) if use_extracted_dir else tempfile.TemporaryDirectory()

        with dir_context as tmpdir:
            try:
                if not use_extracted_dir:
                    # Extract the nemo file into the temporary directory
                    filter_fn = None
                    if return_config:
                        filter_fn = lambda name: '.yaml' in name
                    members = self._filtered_tar_info(restore_path, filter_fn=filter_fn)
                    self._unpack_nemo_file(path2file=restore_path, out_folder=tmpdir, members=members)

                # Change current working directory to
                os.chdir(tmpdir)
                if override_config_path is None:
                    config_yaml = self.model_config_yaml
                else:
                    # can be str path or OmegaConf / DictConfig object
                    config_yaml = override_config_path
                if not isinstance(config_yaml, (OmegaConf, DictConfig)):
                    conf = OmegaConf.load(config_yaml)
                    if override_config_path is None:
                        conf = resolve_model_config(conf)
                else:
                    conf = config_yaml
                    if override_config_path is not None:
                        # Resolve the override config
                        conf = OmegaConf.to_container(conf, resolve=True)
                        conf = OmegaConf.create(conf)
                # If override is top level config, extract just `model` from it
                if 'model' in conf:
                    conf = conf.model

                if return_config:
                    instance = conf
                    return instance
                else:
                    if app_state.model_parallel_size is not None and app_state.model_parallel_size > 1:
                        model_weights = self._inject_model_parallel_rank_for_ckpt(tmpdir, self.model_weights_ckpt)
                    else:
                        model_weights = os.path.join(tmpdir, self.model_weights_ckpt)
                OmegaConf.set_struct(conf, True)
                os.chdir(cwd)
                # get the class
                calling_cls._set_model_restore_state(is_being_restored=True, folder=tmpdir)
                artifact_context = self._artifact_restore_context.set((tmpdir, self.allow_external_artifacts))
                skip_init = self._should_skip_weight_init(calling_cls, conf, strict)
                init_ctx = skip_redundant_weight_init() if skip_init else nullcontext()
                nested_restore_token = self._in_restore_from.set(False)
                try:
                    with init_ctx:
                        instance = calling_cls.from_config_dict(config=conf, trainer=trainer)
                    if skip_init and not uses_strict_module_loader(type(instance)):
                        instance = calling_cls.from_config_dict(config=conf, trainer=trainer)
                finally:
                    self._in_restore_from.reset(nested_restore_token)
                    self._artifact_restore_context.reset(artifact_context)
                instance = instance.to(map_location)
                # add load_state_dict override
                if app_state.model_parallel_size is not None and app_state.model_parallel_size > 1:
                    model_weights = self._inject_model_parallel_rank_for_ckpt(tmpdir, self.model_weights_ckpt)
                state_dict = self._load_state_dict_from_disk(model_weights, map_location=map_location)
            except BaseException:
                calling_cls._set_model_restore_state(*previous_restore_state)
                raise
            finally:
                os.chdir(cwd)

        return (conf, instance, state_dict)

    def modify_state_dict(self, conf, state_dict):
        """
        Utility method that allows to modify the state dict before loading parameters into a model.
        Args:
            conf: A model level OmegaConf object.
            state_dict: The state dict restored from the checkpoint.
        Returns:
            A potentially modified state dict.
        """

        # NOTE and TODO (sandeepsub) This is duplicated across save_restore_connector and nlp_save_restore_connector.
        # This shouldn't be here.
        if conf.get('megatron_amp_O2', False):
            new_state_dict = {}
            for key in state_dict.keys():
                new_key = key.replace('model.', 'model.module.', 1)
                new_state_dict[new_key] = state_dict[key]
            state_dict = new_state_dict
        return state_dict

    def load_instance_with_state_dict(self, instance, state_dict, strict):
        """
        Utility method that loads a model instance with the (potentially modified) state dict.

        Args:
            instance: ModelPT subclass instance.
            state_dict: The state dict (which may have been modified)
            strict: Bool, whether to perform strict checks when loading the state dict.
        """
        instance.load_state_dict(state_dict, strict=strict)
        instance._set_model_restore_state(is_being_restored=False)

    def restore_from(
        self,
        calling_cls,
        restore_path: str,
        override_config_path: Optional[Union[OmegaConf, str]] = None,
        map_location: Optional[torch.device] = None,
        strict: bool = True,
        return_config: bool = False,
        trainer: Trainer = None,
        validate_access_integrity: bool = True,
    ):
        """
        Restores model instance (weights and configuration) into .nemo file

        Args:
            restore_path: path to .nemo file from which model should be instantiated
            override_config_path: path to a yaml config that will override the internal
                config file or an OmegaConf / DictConfig object representing the model config.
            map_location: Optional torch.device() to map the instantiated model to a device.
                By default (None), it will select a GPU if available, falling back to CPU otherwise.
            strict: Passed to load_state_dict. By default True
            return_config: If set to true, will return just the underlying config of the restored
                model as an OmegaConf DictConfig object without instantiating the model.
            trainer: An optional Trainer object, passed to the model constructor.

        Example:
            ```
            model = nemo.collections.asr.models.EncDecCTCModel.restore_from('asr.nemo')
            assert isinstance(model, nemo.collections.asr.models.EncDecCTCModel)
            ```

        Returns:
            An instance of type cls or its underlying config (if return_config is set).
        """
        app_state = AppState()
        previous_restore_state = (app_state.is_model_being_restored, app_state.nemo_file_folder)
        try:
            # Get path where the command is executed - the artifacts will be "retrieved" there
            # (original .nemo behavior)
            restore_token = self._in_restore_from.set(True)
            try:
                loaded_params = self.load_config_and_state_dict(
                    calling_cls,
                    restore_path,
                    override_config_path,
                    map_location,
                    strict,
                    return_config,
                    trainer,
                    validate_access_integrity,
                )
            finally:
                self._in_restore_from.reset(restore_token)
            if not isinstance(loaded_params, tuple) or return_config is True:
                return loaded_params
            conf, instance, state_dict = loaded_params
            state_dict = self.modify_state_dict(conf, state_dict)
            self.load_instance_with_state_dict(instance, state_dict, strict)
            logging.info(f'Model {instance.__class__.__name__} was successfully restored from {restore_path}.')
            return instance
        finally:
            calling_cls._set_model_restore_state(*previous_restore_state)

    def extract_state_dict_from(self, restore_path: str, save_dir: str, split_by_module: bool = False):
        """
        Extract the state dict(s) from a provided .nemo tarfile and save it to a directory.

        Args:
            restore_path: path to .nemo file from which state dict(s) should be extracted
            save_dir: directory in which the saved state dict(s) should be stored
            split_by_module: bool flag, which determins whether the output checkpoint should
                be for the entire Model, or the individual module's that comprise the Model

        Example:
            To convert the .nemo tarfile into a single Model level PyTorch checkpoint::

                state_dict = nemo.collections.asr.models.EncDecCTCModel.extract_state_dict_from('asr.nemo', './ckpts')

            To restore a model from a Model level checkpoint::

                model = nemo.collections.asr.models.EncDecCTCModel(cfg)  # or any other method of restoration
                model.load_state_dict(torch.load("./ckpts/model_weights.ckpt"))

            To convert the .nemo tarfile into multiple Module level PyTorch checkpoints::

                state_dict = nemo.collections.asr.models.EncDecCTCModel.extract_state_dict_from(
                    'asr.nemo', './ckpts', split_by_module=True
                )

            To restore a module from a Module level checkpoint::

                model = nemo.collections.asr.models.EncDecCTCModel(cfg)  # or any other method of restoration

                # load the individual components
                model.preprocessor.load_state_dict(torch.load("./ckpts/preprocessor.ckpt"))
                model.encoder.load_state_dict(torch.load("./ckpts/encoder.ckpt"))
                model.decoder.load_state_dict(torch.load("./ckpts/decoder.ckpt"))

        Returns:
            The state dict that was loaded from the original .nemo checkpoint
        """

        cwd = os.getcwd()

        save_dir = os.path.abspath(save_dir)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                self._unpack_nemo_file(path2file=restore_path, out_folder=tmpdir)
                os.chdir(tmpdir)
                model_weights = os.path.join(tmpdir, self.model_weights_ckpt)
                state_dict = self._load_state_dict_from_disk(model_weights)

                if not split_by_module:
                    filepath = os.path.join(save_dir, self.model_weights_ckpt)
                    self._save_state_dict_to_disk(state_dict, filepath)

                else:
                    key_set = set([key.split(".")[0] for key in state_dict.keys()])
                    for primary_key in key_set:
                        inner_keys = [key for key in state_dict.keys() if key.split(".")[0] == primary_key]
                        state_dict_subset = {
                            ".".join(inner_key.split(".")[1:]): state_dict[inner_key] for inner_key in inner_keys
                        }
                        filepath = os.path.join(save_dir, f"{primary_key}.ckpt")
                        self._save_state_dict_to_disk(state_dict_subset, filepath)

                logging.info(f'Checkpoints from {restore_path} were successfully extracted into {save_dir}.')
            finally:
                os.chdir(cwd)

        return state_dict

    def register_artifact(self, model, config_path: str, src: str, verify_src_exists: bool = True):
        """
        Register model artifacts with this function. These artifacts (files) will be included inside .nemo file
        when model.save_to("mymodel.nemo") is called.

        How it works:

        1. It always returns existing absolute path which can be used during Model constructor call
            EXCEPTION: src is None or "" in which case nothing will be done and src will be returned
        2. It will add (config_path, model_utils.ArtifactItem()) pair to self.artifacts

            .. code-block::

              If "src" starts with "nemo:":
                  resolve its relative suffix within the current extracted model directory;
                  this takes precedence over a local filename with the same spelling.
              elif restoring an archive without external-artifact permission:
                  resolve the bundled relative path or its legacy bundled basename.
              elif "src" is a local existing path:
                  return its absolute path.
              else:
                  try legacy bundled-basename resolution, then apply missing-source handling.

        Archive references must resolve within the extracted model directory. During restoration,
        unprefixed paths also resolve to bundled files unless the caller enables ``allow_external_artifacts``.

        WARNING: use .register_artifact calls in your models' constructors.
        The returned path is not guaranteed to exist after you have exited your model's constructor.

        Args:
            model: ModelPT object to register artifact for.
            config_path (str): Artifact key. Usually corresponds to the model config.
            src (str): Path to artifact.
            verify_src_exists (bool): If set to False, then the artifact is optional and register_artifact will return
                None even if src is not found. Defaults to True.

        Returns:
            str: If src is not None or empty it always returns absolute path which is guaranteed to exists during model
                instance life
        """
        app_state = AppState()
        restore_context = self._artifact_restore_context.get()
        restore_folder = restore_context[0] if restore_context is not None else app_state.nemo_file_folder
        restoring = restore_context is not None or (app_state.is_model_being_restored and restore_folder is not None)
        allow_external = restore_context[1] if restore_context is not None else self.allow_external_artifacts

        artifact_item = model_utils.ArtifactItem()

        # This is for backward compatibility, if the src objects exists simply inside of the tarfile
        # without its key having been overriden, this pathway will be used.
        src_obj_name = os.path.basename(src)
        if restore_folder is not None:
            src_obj_path = os.path.abspath(os.path.join(restore_folder, src_obj_name))
        else:
            src_obj_path = src_obj_name

        # Archive references always use the extracted model directory.
        if src.startswith("nemo:"):
            return_path = self._resolve_archive_artifact(restore_folder, src[5:])
            artifact_item.path_type = model_utils.ArtifactPathType.TAR_PATH

        elif restoring and not allow_external:
            return_path = self._resolve_restored_artifact(restore_folder, src)
            if not os.path.exists(return_path) and not verify_src_exists:
                logging.warning("Optional artifact %s was not found in the extracted model directory.", config_path)
                return None
            artifact_item.path_type = model_utils.ArtifactPathType.TAR_PATH

        # src is a local existing path - register artifact and return exact same path for usage by the model
        elif os.path.exists(os.path.abspath(src)):
            return_path = os.path.abspath(src)
            artifact_item.path_type = model_utils.ArtifactPathType.LOCAL_PATH

        # backward compatibility implementation
        elif os.path.exists(src_obj_path):
            return_path = src_obj_path
            artifact_item.path_type = model_utils.ArtifactPathType.TAR_PATH
        else:
            if verify_src_exists:
                raise FileNotFoundError(
                    f"src path does not exist or it is not a path in nemo file. "
                    f"src value I got was: {src}. Absolute: {os.path.abspath(src)}"
                )
            else:
                # artifact is optional and we simply return None
                logging.warning(
                    f"src path does not exist or it is not a path in nemo file. "
                    f"src value I got was: {src}. Absolute: {os.path.abspath(src)}"
                )
                return None

        if not os.path.exists(return_path):
            nemo_folder = restore_folder
            existing_files = os.listdir(nemo_folder) if nemo_folder and os.path.isdir(nemo_folder) else []
            raise FileNotFoundError(
                f"Artifact not found at expected path: {return_path}\n"
                f"  src: {src}\n"
                f"  nemo_file_folder: {nemo_folder}\n"
                f"  Files in nemo_file_folder: {existing_files}"
            )

        if restoring and not allow_external:
            artifact_item.path = "nemo:" + os.path.relpath(return_path, os.path.realpath(restore_folder))
        else:
            artifact_item.path = os.path.abspath(src)
        model.artifacts[config_path] = artifact_item
        # we were called by ModelPT
        if hasattr(model, "cfg"):
            with open_dict(model._cfg):
                OmegaConf.update(model.cfg, config_path, return_path)
        return return_path

    def _handle_artifacts(self, model, nemo_file_folder):
        tarfile_artifacts = []
        app_state = AppState()

        # aggregate artifacts from self and all children recursively
        artifacts_containers = []
        for _, config_path, module in model.named_nemo_modules():
            if module.has_artifacts():  # NeMo model with artifacts
                artifacts_containers.append((config_path, module.artifacts))

        if len(artifacts_containers) > 0 and (not hasattr(model, "artifacts") or model.artifacts is None):
            # model has no artifacts, but submodules have some
            model.artifacts = dict()
        for config_path, artifacts in artifacts_containers:
            for subconf_path, artiitem in artifacts.items():
                conf_path = f"{config_path}.{subconf_path}" if config_path else f"{subconf_path}"
                if artiitem.path_type == model_utils.ArtifactPathType.LOCAL_PATH:
                    if not os.path.exists(artiitem.path):
                        raise FileNotFoundError(f"Artifact {conf_path} not found at location: {artiitem.path}")

                    # Generate new uniq artifact name and copy it to nemo_file_folder
                    # Note uuid.uuid4().hex is guaranteed to be 32 character long
                    artifact_base_name = os.path.basename(artiitem.path)
                    artifact_uniq_name = f"{uuid.uuid4().hex}_{artifact_base_name}"
                    robust_copy(artiitem.path, os.path.join(nemo_file_folder, artifact_uniq_name))

                    # Update artifacts registry
                    artiitem.hashed_path = "nemo:" + artifact_uniq_name
                    model.artifacts[conf_path] = artiitem

                elif artiitem.path_type == model_utils.ArtifactPathType.TAR_PATH:
                    # process all tarfile artifacts in one go, so preserve key-value pair
                    tarfile_artifacts.append((conf_path, artiitem))
                    if subconf_path:  # artifact from submodule
                        model.artifacts[conf_path] = artiitem

                else:
                    raise ValueError("Directly referencing artifacts from other nemo files isn't supported yet")

        # Process current tarfile artifacts by unpacking the previous tarfile and extract the artifacts
        # that are currently required.
        # artifacts can be native (from the model itself) and from submodules
        restoration_paths: Set[str] = set()  # model + submodules restoration paths, handle only unique paths
        model_metadata = app_state.get_model_metadata_from_guid(model.model_guid)
        if model_metadata.restoration_path is not None:
            restoration_paths.add(model_metadata.restoration_path)
        # aggregate restoration paths for all submodules recursively
        for module in model.modules():
            if isinstance(module, nemo_classes.ModelPT):  # if NeMo model
                submodule_restoration_path = app_state.get_model_metadata_from_guid(module.model_guid).restoration_path
                if submodule_restoration_path is not None:
                    restoration_paths.add(submodule_restoration_path)
        if len(tarfile_artifacts) > 0 and len(restoration_paths) == 0:
            # TODO: see cases when this can occur, and if we can fix them
            logging.warning("Model contains registered artifacts, but no restoration paths found")
        if len(tarfile_artifacts) > 0 and len(restoration_paths) > 0:

            requested_names = {self._artifact_relative_path(item.path) for _, item in tarfile_artifacts}
            artifact_rel_paths = {}
            for path in restoration_paths:
                if self.model_extracted_dir:
                    artifact_rel_paths[path] = self._filtered_recursive_walk(
                        path,
                        filter_fn=lambda query, root=path: os.path.normpath(os.path.relpath(query, root))
                        in requested_names,
                    )
                else:
                    artifact_rel_paths[path] = self._filtered_tar_info(
                        path,
                        filter_fn=lambda query: os.path.normpath(query) in requested_names,
                    )
            # Need to step into nemo archive to extract file
            # Get path where the command is executed - the artifacts will be "retrieved" there
            # (original .nemo behavior)
            cwd = os.getcwd()
            # Step into the nemo archive to try and find the file
            # TemporaryDirectory context must always be outer to try-catch chdir otherwise it crashes on Windows
            with tempfile.TemporaryDirectory() as archive_dir:
                try:
                    # unpack artifacts from all restorations paths (nemo checkpoints)
                    # in nemo checkpoints all resources contain hash in name, so there should be no collisions
                    for path in restoration_paths:
                        if self.model_extracted_dir:
                            for rel_path in artifact_rel_paths[path]:
                                relative = os.path.relpath(rel_path, path)
                                source = self._resolve_archive_artifact(path, relative)
                                destination = self._resolve_archive_artifact(archive_dir, relative)
                                os.makedirs(os.path.dirname(destination), exist_ok=True)
                                robust_copy(source, destination)
                        else:
                            self._unpack_nemo_file(
                                path2file=path, out_folder=archive_dir, members=artifact_rel_paths[path]
                            )
                    os.chdir(archive_dir)
                    for conf_path, artiitem in tarfile_artifacts:
                        artifact_uniq_name = self._artifact_relative_path(artiitem.path)
                        source = self._resolve_archive_artifact(archive_dir, artifact_uniq_name)
                        destination = self._resolve_archive_artifact(nemo_file_folder, artifact_uniq_name)
                        os.makedirs(os.path.dirname(destination), exist_ok=True)
                        robust_copy(source, destination)

                        # Update artifacts registry
                        new_artiitem = model_utils.ArtifactItem()
                        new_artiitem.path = "nemo:" + artifact_uniq_name
                        new_artiitem.path_type = model_utils.ArtifactPathType.TAR_PATH
                        model.artifacts[conf_path] = new_artiitem
                finally:
                    # change back working directory
                    os.chdir(cwd)

    @staticmethod
    def _update_subconfigs(model: "nemo_classes.ModelPT", path2yaml_file):
        """
        Update subconfigs of the model if ModelPT has submodules
        Should be called before updating artifacts paths
        """
        if not model.has_nemo_submodules():
            # no submodules => nothing to update
            return
        conf = OmegaConf.load(path2yaml_file)
        # update subconfigs for all children recoursively
        # parent configs updated before children
        for _, conf_path, submodule in model.named_nemo_modules():
            if not conf_path:  # self
                continue
            OmegaConf.update(conf, conf_path, submodule.cfg)
        with open(path2yaml_file, 'w', encoding='utf-8') as fout:
            OmegaConf.save(config=conf, f=fout, resolve=True)

    def _update_artifact_paths(self, model, path2yaml_file):
        if hasattr(model, "artifacts") and model.artifacts is not None and len(model.artifacts) > 0:
            conf = OmegaConf.load(path2yaml_file)
            for conf_path, item in model.artifacts.items():
                if item.hashed_path is None:
                    OmegaConf.update(conf, conf_path, item.path)
                else:
                    OmegaConf.update(conf, conf_path, item.hashed_path)
            with open(path2yaml_file, 'w', encoding='utf-8') as fout:
                OmegaConf.save(config=conf, f=fout, resolve=True)

    def _inject_model_parallel_rank_for_ckpt(self, dirname, basename):
        model_weights = os.path.join(dirname, basename)
        model_weights = inject_model_parallel_rank(model_weights)
        return model_weights

    @staticmethod
    def _make_nemo_file_from_folder(filename, source_dir):
        if is_multistorageclient_url(filename):
            SaveRestoreConnector._make_nemo_file_from_folder_with_multistorageclient(filename, source_dir)
        else:
            dirname = os.path.dirname(filename)
            os.makedirs(dirname, exist_ok=True)
            with tarfile.open(filename, "w:") as tar:
                tar.add(source_dir, arcname=".")

    @staticmethod
    def _make_nemo_file_from_folder_with_multistorageclient(filename, source_dir):
        msc = import_multistorageclient()
        # Use PurePosixPath for cloud storage paths which always use forward slashes
        filename_with_extension = PurePosixPath(filename).name
        with tempfile.TemporaryDirectory() as tmpdir:
            tar_file = os.path.join(tmpdir, filename_with_extension)
            with tarfile.open(tar_file, "w:") as tar:
                tar.add(source_dir, arcname=".")
            start_time = time.time()
            msc.upload_file(filename, tar_file)
            logging.debug(
                f"Time spent for msc.upload_file from {tar_file} to {filename}: {time.time() - start_time:.4f}"
            )

    @staticmethod
    def _resolve_archive_artifact(folder: str, source: str) -> str:
        """Resolve an archive-relative artifact within the extracted model directory."""
        if folder is None or not source or os.path.isabs(source):
            raise ValueError("Archive artifact references require an extracted directory and a relative file path.")
        root = os.path.realpath(folder)
        resolved = os.path.realpath(os.path.join(root, source))
        try:
            contained = os.path.commonpath([root, resolved]) == root
        except ValueError:
            contained = False
        if not contained:
            raise ValueError("Archive artifact reference must remain within the extracted model directory.")
        return resolved

    @classmethod
    def _resolve_restored_artifact(cls, folder: str, source: str) -> str:
        """Resolve current and legacy references to bundled artifacts during restoration."""
        if folder is None:
            raise ValueError("Restored artifacts require an extracted model directory.")
        try:
            relative = os.path.relpath(source, folder) if os.path.isabs(source) else source
            resolved = cls._resolve_archive_artifact(folder, relative)
        except ValueError:
            resolved = cls._resolve_archive_artifact(folder, os.path.basename(source))
        if not os.path.exists(resolved):
            resolved = cls._resolve_archive_artifact(folder, os.path.basename(source))
        return resolved

    @staticmethod
    def _artifact_relative_path(path: str) -> str:
        name = path.split('nemo:', 1)[1] if 'nemo:' in path else os.path.basename(path)
        name = os.path.normpath(name)
        if os.path.isabs(name) or name in ('.', '..') or name.startswith('..' + os.sep):
            raise ValueError('Artifact references must remain archive-relative.')
        return name

    @staticmethod
    def _is_safe_path(member, extract_to):
        return is_safe_tar_member(member, os.path.realpath(extract_to))

    @staticmethod
    def _safe_extract(tar, out_folder: str, members=None):
        return safe_extract(tar, out_folder, members=members, skip_unsafe=True)

    @staticmethod
    def _filtered_tar_info(tar_path: str, filter_fn: Optional[Callable[[str], bool]] = None) -> list[tarfile.TarInfo]:
        """
        Returns the members of the tarball filtered by a function
        """
        with SaveRestoreConnector._tar_open(tar_path) as tar:
            members = tar.getmembers()
            if filter_fn is None:
                return members

            return [x for x in members if filter_fn(x.name)]

    @staticmethod
    def _filtered_recursive_walk(path: str, filter_fn: Optional[Callable[[str], bool]] = None) -> list[str]:
        """
        Returns the result of recursive walking a path and filtering each element
        """
        if not os.path.isdir(path):
            raise NotADirectoryError(f"Expected {path=} to be a directory")

        filtered_rel_paths = []
        for root, _, files in os.walk(path):
            for f in files:
                full_rel_path = os.path.join(root, f)
                if filter_fn is None or filter_fn(full_rel_path):
                    filtered_rel_paths.append(full_rel_path)
        return filtered_rel_paths

    @staticmethod
    @contextmanager
    def _tar_open(path2file: str) -> Generator[tarfile.TarFile, None, None]:
        if not os.path.exists(path2file):
            raise FileNotFoundError(f"{path2file} does not exist")

        # we start with an assumption of uncompressed tar,
        # which should be true for versions 1.7.0 and above
        tar_header = "r:"
        try:
            tar_test = tarfile.open(path2file, tar_header)
            tar_test.close()
        except tarfile.ReadError:
            # can be older checkpoint => try compressed tar
            tar_header = "r:gz"

        tar = tarfile.open(path2file, tar_header, copybufsize=1024 * 1024)
        try:
            yield tar
        finally:
            tar.close()

    @staticmethod
    def _unpack_nemo_file(path2file: str, out_folder: str, members: Optional[list[str]] = None) -> str:
        """
        Unpack a nemo file.
        """
        if is_multistorageclient_url(path2file):
            out_folder = SaveRestoreConnector._unpack_nemo_file_with_multistorageclient(path2file, out_folder, members)
        else:
            with SaveRestoreConnector._tar_open(path2file) as tar:
                if members is None:
                    SaveRestoreConnector._safe_extract(tar, out_folder)
                else:
                    SaveRestoreConnector._safe_extract(tar, out_folder, members)
        return out_folder

    @staticmethod
    def _unpack_nemo_file_with_multistorageclient(
        path2file: str, out_folder: str, members: Optional[list[str]] = None
    ) -> str:
        """
        Unpack a nemo file with multistorageclient.
        """
        msc = import_multistorageclient()
        if not msc.os.path.exists(path2file):
            raise FileNotFoundError(f"{path2file} does not exist")

        with tempfile.TemporaryDirectory() as tmpdir:
            # Use PurePosixPath for cloud storage paths which always use forward slashes
            filename_with_extension = PurePosixPath(path2file).name
            downloaded_file_path = os.path.join(tmpdir, filename_with_extension)
            start_time = time.time()
            msc.download_file(path2file, downloaded_file_path)
            logging.info(
                f"Time spent for msc.download_file from {downloaded_file_path}: {time.time() - start_time:.4f}"
            )

            # we start with an assumption of uncompressed tar,
            # which should be true for versions 1.7.0 and above
            tar_header = "r:"
            try:
                tar_test = tarfile.open(downloaded_file_path, tar_header)
                tar_test.close()
            except tarfile.ReadError:
                # can be older checkpoint => try compressed tar
                tar_header = "r:gz"
            tar = tarfile.open(downloaded_file_path, tar_header, copybufsize=1024 * 1024)
            if members is None:
                SaveRestoreConnector._safe_extract(tar, out_folder)
            else:
                SaveRestoreConnector._safe_extract(tar, out_folder, members)
            tar.close()
        return out_folder

    def _should_skip_weight_init(self, calling_cls, conf, strict: bool) -> bool:
        """Skip random weight init only during strict ``restore_from`` with PyTorch's strict loader."""
        if (
            not strict
            or not self._in_restore_from.get()
            or type(self).load_instance_with_state_dict is not SaveRestoreConnector.load_instance_with_state_dict
        ):
            return False
        resolver = getattr(calling_cls, "resolve_config_target_class", None)
        target_cls = resolver(conf) if callable(resolver) else calling_cls
        return target_cls is not None and uses_strict_module_loader(target_cls)

    @staticmethod
    def _save_state_dict_to_disk(state_dict, filepath):
        torch.save(state_dict, filepath)

    @staticmethod
    def _load_state_dict_from_disk(model_weights, map_location='cpu'):
        """
        Load model state dict from disk.

        Args:
            model_weights: Path to the checkpoint file
            map_location: Device to map tensors to

        Returns:
            State dict loaded from checkpoint

        """
        try:
            # Use torch's default weights_only handling so TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD is honored.
            return torch.load(model_weights, map_location=map_location)
        except Exception as e:
            logging.error(f"Failed to load checkpoint: {e}")
            raise e

    @property
    def allow_external_artifacts(self) -> bool:
        """Whether the caller permits local artifact paths during restoration."""
        return self._allow_external_artifacts

    @property
    def model_config_yaml(self) -> str:
        """
        Get the path to the model config yaml file.
        """
        return self._model_config_yaml

    @model_config_yaml.setter
    def model_config_yaml(self, path: str):
        self._model_config_yaml = path

    @property
    def model_weights_ckpt(self) -> str:
        """
        Get the path to the model weights checkpoint file.
        """
        return self._model_weights_ckpt

    @model_weights_ckpt.setter
    def model_weights_ckpt(self, path: str):
        self._model_weights_ckpt = path

    @property
    def model_extracted_dir(self) -> Optional[str]:
        """
        Get the path to the model extracted directory.
        """
        return self._model_extracted_dir

    @model_extracted_dir.setter
    def model_extracted_dir(self, path: Optional[str]):
        self._model_extracted_dir = path

    @property
    def pack_nemo_file(self) -> bool:
        """
        Get the flag for packing a nemo file.
        """
        return self._pack_nemo_file

    @pack_nemo_file.setter
    def pack_nemo_file(self, save_nemo_file: bool):
        self._pack_nemo_file = save_nemo_file
