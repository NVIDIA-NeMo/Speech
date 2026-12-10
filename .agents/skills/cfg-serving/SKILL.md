---
name: cfg-serving
description: Resume, refresh context, or continue the NeMo CFG serving work for EasyMagpie / Nemotron TTS V2 in vLLM-Omni. The current task ports CFG serving with preemption from branch nemotts-117 (vLLM-Omni 0.24) onto main's vLLM-Omni 0.32 serving, using the state, plan, ledger and evidence in work/cfg_port. Use for this project's handoffs and execution, not for unrelated NeMo development.
---

# CFG serving

Resolve paths below from the NeMo repository root. The current task's folder is `work/cfg_port/`.

0. Run commands inside the devcontainer with `env -u PYTHONPATH` (see WORKFLOW.md, Environment).
1. Read `work/cfg_port/STATUS.md` for the current phase, blockers, next action and evidence pointers.
2. Read `work/cfg_port/WORKFLOW.md` for the environment, the authorization rules, and the resume and update
   procedure.
3. Read `work/cfg_port/PORT_PLAN.md` for the phases and their gates. Before touching a file the port changes, read
   its rows in `work/cfg_port/PORT_LEDGER.md`.
4. Read `work/cfg_port/CONTEXT.md` when background is needed: what main changed for vLLM-Omni 0.32, what the CFG
   branch adds, where they collide, and which upstream facts must be re-checked.
5. Follow only the evidence references needed for the user's request. Earlier tasks are read-only archives, each
   with `CONTEXT.md` as its entry point: `work/nemotts-117-dev_notes/` (preemption) and
   `work/nemotts-114-dev_notes/` (sync and async CFG).

For a context refresh, report status and next steps without launching workloads.
For a continuation, perform eligible work within existing authorization. A recorded GPU stop requires recovery
confirmation after that stop before any device query or workload; invoking this skill does not confirm recovery.

Keep changing facts in STATUS.md, decisions per file and per test in PORT_LEDGER.md, and detailed evidence in
`work/cfg_port/`. Do not embed checkpoint numbers, capture names, or acceptance totals in this entry point.
If the work directory is unavailable, report the missing state rather than reconstructing it from memory or
starting a new evaluation.
