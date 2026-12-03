"""VLM orchestrator: reads the instruction monitor into a Command, feeds single-part
sub-instructions to the VLA and judges each sub-task's progress (plan §0).

    monitorview image --(MonitorReader: oracle | Qwen2.5-VL)--> Command
    Command.subtasks() --(subtask_instruction)--> "pick one <part> from the box ..." --> VLA
    trayview images --(ProgressJudge: oracle | Qwen2.5-VL)--> in_progress | done | failed
    closed_loop.run_command_episode ties them together
"""
from taska.orchestrator.closed_loop import LoopConfig, latency_steps, run_command_episode  # noqa: F401
from taska.orchestrator.monitor_reader import (  # noqa: F401
    PROMPT,
    HFVLMMonitorReader,
    MonitorReader,
    MonitorReadResult,
    OracleMonitorReader,
    compare_reads,
    make_monitor_reader,
    match_part_name,
    parse_monitor_json,
)
from taska.orchestrator.orchestrator import CommandOrchestrator, PlanResult  # noqa: F401
from taska.orchestrator.progress_judge import (  # noqa: F401
    Judgement,
    OracleProgressJudge,
    ProgressJudge,
    VLMProgressJudge,
    make_progress_judge,
    parse_judge_json,
    status_from_pair,
)
