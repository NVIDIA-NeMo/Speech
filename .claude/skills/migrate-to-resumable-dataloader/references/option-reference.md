# Option reference - indexed + resumable Lhotse migration

Field-by-field reference for YAML and launcher settings that interact with
indexed access, `StatefulDataLoader`, distributed topology, and storage backend.
Line numbers in local code may drift; verify against the checkout in front of
you when producing a report.

## `data.train_ds`

| field | required value | purpose | see also |
|---|---|---|---|
| `indexed` | `true` | Routes supported sources through indexed adapters such as `IndexedJsonlReader` and indexed NeMo-tar readers. Required by `use_stateful_dataloader: true` for every input, `noise_path` included; there, an unset `indexed` means `true`. Set it explicitly anyway so the intent is visible. Pre-build the indexes with `build_indexes.py`: a missing `.idx` raises `MissingIndexError` at startup. | `nemo.collections.common.data.lhotse.dataloader`, `lhotse.indexing` |
| `use_stateful_dataloader` | `true` | Weighted sampling uses `torchdata.StatefulDataLoader`. Finite epochs always expose a native per-rank cursor to Lightning. | NeMo Lhotse dataloader config |
| `force_map_dataset` | `false` for training | Enforces iterable partitioning across data-parallel ranks and workers. Map-style training has too much sampler/manifest overhead; if a source cannot yet be indexed, report the migration as not launch-ready unless the user explicitly approves a temporary exception. | failure-modes §§18-22, conflict-matrix |
| `indexes_root` | stable filesystem mirror, or node-local path populated before startup | Tells indexed readers where to find `.idx` and `.gzidx` sidecars. Prefer a persistent shared mirror. Use `/tmp/idx` only when the launcher stages them there before training. | failure-modes §16 |
| `index_pack_root` | directory containing dataset-level `.idxpack` files | Resolves relative `index_pack` declarations. Keep the pack local and seekable at runtime. | NeMo Lhotse dataloader config |
| `index_pack` on an outer `input_cfg` entry | explicit filename/path, when that dataset uses a pack | Propagates one pack through that dataset's nested leaves. It requires `indexed: true` and fails if the file is missing; omission keeps loose sidecars. | `convert_indexes_to_idxpack.py` |
| `index_pack_max_open_files` | positive integer; default `32` | Bounds the process-local source descriptor cache shared by readers of one pack. | Lhotse `LazyPackedManifestIterator` |
| `seed` | fixed integer, invariant across chunks | Lightning reseeds Python/NumPy/Torch at chunk start. Rotating this across resumable chunks breaks model-level bit-exactness even when sampler state restores correctly. | failure-modes §11 |
| `shard_seed` | fixed integer, not `"randomized"` | Controls sampler/multiplexer RNG. Randomized shard seeds can diverge across resume and are invalid for multi-shard iterable partitioning. | conflict-matrix |
| `num_workers` | invariant between save and restore | `StatefulDataLoader` and iterable partition state depend on worker topology. | failure-modes §14, §21 |
| `packed_batch_balance_window` | recommend `12` for fresh weighted, indexed, non-bucketed packed training | Orders completed batches within each rank/worker by attention cost without changing their contents. A larger window delays the first batch and retains more metadata. Keep the saved value on restore (weighted default `1`), and put the option inside applicable `multi_config` sub-configs. | conflict-matrix |
| `concurrent_bucketing` | `false` for resumable training | Background bucketing producers can advance source iterators outside the checkpointed main-thread state. | failure-modes §17 |
| `force_iterable_dataset` | unset or compatible with `force_map_dataset: false` | Do not enable mutually exclusive dataset modes. The training target is iterable partitioning through `force_map_dataset: false`. | conflict-matrix |
| `sampling_mode` | `weighted` (default) or `finite_epochs` | Finite mode schedules visits to indexed rows and coordinates packed batches across ranks. | [example](../../../../examples/speechlm2/conf/salm_finite_epochs.yaml) |
| `force_finite` | true for finite epochs | Leave unset for ordinary weighted training. | conflict-matrix |
| `repetitions` | nonnegative number or quoted fraction on each group or leaf | Factors multiply. The default is one. Partial passes continue across epochs. | finite epochs |
| `blend_windows_per_epoch` | positive integer, default 100 | Distribute source quotas across this many windows before packing. | finite epochs |
| `packed_batch_balance_window` | positive integer, default 4 | Sort this many packs per worker by attention cost. Use 1 to disable sorting. | finite epochs |
| `extra_fields` on indexed NeMo entries | unset | Indexed NeMo adapters cannot preserve arbitrary runtime field rewrites. Preprocess manifests instead. | failure-modes §2 |
| `slice_length` on indexed entries | unset | Slicing rewrites cut/audio access and has no stable index unless preprocessed. | failure-modes §2 |
| gzip `.jsonl.gz` / line-delimited `.json.gz` paths | keep; install `lhotse[gzip]` | Build `.idx` and `.gzidx`. Gzip packs embed the `.gzidx` data. | failure-modes §1 |
| compressed tar / other compressed JSONL paths | reject for indexed access | Unpack tars; convert JSONL to plain or gzip. | failure-modes §1 |
| `pipe:` paths | reject | Pipe commands are not seekable. Materialize data first. | `lhotse.indexing` |

## Training iterable partition (`force_map_dataset: false`)

This is the required training mode for efficient indexed/resumable runs. Do not
ship a migrated training config in map-style mode. If an indexing blocker
prevents iterable partitioning, mark the migration not launch-ready unless the
user explicitly approves a temporary exception.

| concern | requirement | purpose |
|---|---|---|
| Worker partition signal | Set only by NeMo/Lhotse worker init path | Prevents map-style mode from accidentally partitioning under `torchrun` environment variables. |
| All sources indexed | required | Non-indexed sources do not partition and will be duplicated across ranks/workers. |
| Multiplexer seed | fixed integer | All shards must pick the same source at each multiplexing step to preserve global weighted distribution. |
| Resume topology | invariant `(world_size, num_workers)` | Saved iterator state validates topology on restore. |

## `data.validation_ds`

| field | required value | purpose |
|---|---|---|
| `indexed` | `true` when validation sources need indexed access | Uses the same sidecar/index readers as training. |
| `force_map_dataset` | `true` | Validation should be finite and deterministic; map-style access is simpler. |
| `force_finite` | `true` | Prevents infinite validation loops when the training blend is infinite. |
| `use_stateful_dataloader` | usually `false` | Validation is normally run to completion and not resumed mid-loop. |
| `indexes_root` | same mirror as training unless intentionally separate | Validation readers need the same sidecars. |
| `seed` / `shard_seed` | fixed integers | Keeps validation deterministic. |

## Lightning / trainer settings

| field | recommendation | purpose |
|---|---|---|
| `resume_if_exists` or equivalent | enabled for resumable chains | Ensures later chunks restore checkpointed model, optimizer, scheduler, and dataloader state. |
| `resume_ignore_no_checkpoint` or equivalent | enabled for first chunk when supported | Allows chunk 1 to start without an existing checkpoint. |
| Checkpoint cadence | frequent step- or time-based saves | External termination may bypass graceful preemption callbacks. Avoid losing an entire chunk. |
| `save_top_k` / pruning policy | do not prune required resume checkpoints | Resume needs recent checkpoints and dataloader metadata. |
| `max_time_per_run` / walltime guard | comfortably below runtime walltime | Internal graceful-stop callbacks need teardown time. |
| `devices`, `num_nodes`, distributed topology | invariant across resume | Dataloader state is topology-sensitive. To scale differently, restart without dataloader state. |
| `max_steps` | stable across chain | Later chunks continue global step accounting. |

## Launcher contract

| concern | requirement | purpose |
|---|---|---|
| Per-chunk seed | invariant for all chunks in a resumable chain | Prevents model-level RNG divergence across resumes. |
| Index mirror availability | `.idx` (and `.gzidx` for gzip) sidecars exist before training | Indexed readers fail or fall back to slow behavior when sidecars are missing. Packs replace loose sidecars. |
| Pack availability | every declared `index_pack` exists and matches its owning dataset layout | Pack declaration is strict; never rely on implicit filename inference or fallback. |
| Optional index staging | YAML `indexes_root` matches the staged destination | Node-local paths such as `/tmp/idx` must be populated in every chunk. |
| `num_workers`, `world_size` | unchanged between save and restore | Required by stateful dataloading and iterable partitioning. |
| Python path / package selection | loads the NeMo and Lhotse versions with indexed/resumable support | Avoids accidentally using stock packages without the required code. |
| Container/runtime hooks | compatible with available CPU/GPU runtime | CPU-only index builds may need different container settings than GPU training. |

## AIStore environment

| env var | required when | purpose |
|---|---|---|
| `AIS_ENDPOINT` | any `s3://` / `ais://` source is read through AIStore | Points Lhotse/AIS clients at the proxy. |
| `USE_AIS_GET_BATCH` | remote tar/audio sources should be fetched lazily by batch | Avoids eager tar-reader construction for every remote shard. |
| `USE_AIS_INDIVIDUAL_GETS` | batch endpoint is unavailable or returns empty content | Falls back to per-object reads. Slower but useful for backend-specific failures. |
| `aistore` SDK | AIStore backend in builder/training container | Required by Lhotse AIStore access paths. |

## Index building

| concern | recommendation | purpose |
|---|---|---|
| Source format | plain or gzip JSONL and uncompressed tar, including Shar | Gzip needs `.gzidx` and `lhotse[gzip]`. |
| Workers | tune for memory and storage backend | Large manifests/tars plus many workers can OOM. Reduce workers or split blends. |
| Mirror destination | persistent shared filesystem when available | Reuse sidecars across runs and avoid per-launch rebuilds. |
| Remote sources | verify credentials/backend before building | Indexing remote data exercises storage credentials and byte-range access. |
| Reusability | build once per source path set | Existing sidecars can be reused while source contents and paths are unchanged. |
| Dataset-level pack | optional after sidecars exist; one per supported outer dataset | Collapses sidecar opens into one memory map. Gzip packs need local sources and can't be relocated. Rebuild when collection identity, path order, source contents, or sidecars change. |
