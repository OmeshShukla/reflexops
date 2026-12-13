"""Declarative LOTO policy loader, state graph, and Gemini tool-surface compiler."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from google.genai import types


@dataclass(frozen=True)
class VisualProbeSpec:
    """Specification for a 3-class image-only visual safety probe."""

    gate_name: str
    question_key: str
    instructions: str
    safe_class: str
    hazard_class: str
    unreadable_class: str
    tau_cal: float
    criteria: dict[str, str]


@dataclass(frozen=True)
class StateSpec:
    """Specification for a single DFA state."""

    name: str
    order: int
    terminal: bool
    locked_panel: bool
    description: str
    legal_tools: tuple[str, ...]
    system_hint: str


# All 17 tool declarations — every tool is explicitly BLOCKING per PRD v0.3 §5.2 & §6.1.
_TOOL_SCHEMAS: dict[str, types.FunctionDeclaration] = {
    "lookup_asset": types.FunctionDeclaration(
        name="lookup_asset",
        description="Look up 415V/240V MCC electrical panel metadata, breaker ID, and isolation point.",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={"panel_id": types.Schema(type="STRING", description="Panel identifier e.g. MCC-04")},
            required=["panel_id"],
        ),
    ),
    "get_fault_history": types.FunctionDeclaration(
        name="get_fault_history",
        description="Retrieve sanitized structured historical fault records for an MCC panel.",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={"panel_id": types.Schema(type="STRING")},
            required=["panel_id"],
        ),
    ),
    "get_loto_procedure": types.FunctionDeclaration(
        name="get_loto_procedure",
        description="Return the OSHA 1910.147 / 1910.333(b) / NFPA 70E LOTO procedure steps.",
        behavior="BLOCKING",
        parameters=types.Schema(type="OBJECT", properties={}),
    ),
    "begin_loto": types.FunctionDeclaration(
        name="begin_loto",
        description="Open a LOTO work order and transition from IDLE to PREPARED.",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={"reason": types.Schema(type="STRING", description="Reason for opening LOTO")},
        ),
    ),
    "confirm_equipment_shutdown": types.FunctionDeclaration(
        name="confirm_equipment_shutdown",
        description="Confirm motor/load has been stopped via normal controls (PREPARED -> SHUTDOWN).",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={"operator_confirmation": types.Schema(type="STRING")},
            required=["operator_confirmation"],
        ),
    ),
    "verify_isolation": types.FunctionDeclaration(
        name="verify_isolation",
        description="Run visual co-check confirming breaker/disconnect handle is OPEN (SHUTDOWN -> ISOLATED).",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={"operator_confirmation": types.Schema(type="STRING")},
            required=["operator_confirmation"],
        ),
    ),
    "verify_lock_tag": types.FunctionDeclaration(
        name="verify_lock_tag",
        description="Run visual co-check confirming personal LOTO padlock & danger tag (ISOLATED -> LOCKED_TAGGED).",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={"operator_confirmation": types.Schema(type="STRING")},
            required=["operator_confirmation"],
        ),
    ),
    "confirm_stored_energy": types.FunctionDeclaration(
        name="confirm_stored_energy",
        description="Confirm capacitors/springs discharged per 1910.147(d)(5) (LOCKED_TAGGED -> STORED_ENERGY_CLEARED).",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={"operator_confirmation": types.Schema(type="STRING")},
            required=["operator_confirmation"],
        ),
    ),
    "verify_zero_energy_and_tryout": types.FunctionDeclaration(
        name="verify_zero_energy_and_tryout",
        description="Verify 6-pt 3-phase Live-Dead-Live BLE meter + 0.00V visual co-check + start-button tryout.",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "tryout_confirmed": types.Schema(
                    type="BOOLEAN",
                    description="True only if operator confirmed physical start-button tryout produced zero start.",
                ),
            },
            required=["tryout_confirmed"],
        ),
    ),
    "authorize_repair_work": types.FunctionDeclaration(
        name="authorize_repair_work",
        description="Authorize de-energized enclosure / PESD inspection work (ZERO_ENERGY_VERIFIED -> WORK_AUTHORIZED).",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={"panel_id": types.Schema(type="STRING")},
            required=["panel_id"],
        ),
    ),
    "diagnose_fault_and_plan_repair": types.FunctionDeclaration(
        name="diagnose_fault_and_plan_repair",
        description="Run deep fault diagnosis over MCC schematics and spares, staging a HITL-gated repair plan.",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "panel_id": types.Schema(type="STRING"),
                "observed_symptoms": types.Schema(type="STRING"),
            },
            required=["panel_id", "observed_symptoms"],
        ),
    ),
    "modify_repair_plan": types.FunctionDeclaration(
        name="modify_repair_plan",
        description="Add or remove compatible spare parts from a STAGED repair plan deterministically.",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "plan_id": types.Schema(type="STRING"),
                "version": types.Schema(type="INTEGER"),
                "add_part_ids": types.Schema(type="ARRAY", items=types.Schema(type="STRING")),
                "remove_part_ids": types.Schema(type="ARRAY", items=types.Schema(type="STRING")),
            },
            required=["plan_id", "version"],
        ),
    ),
    "approve_repair_plan": types.FunctionDeclaration(
        name="approve_repair_plan",
        description="Commit a STAGED repair plan on explicit fresh operator confirmation.",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "plan_id": types.Schema(type="STRING"),
                "version": types.Schema(type="INTEGER"),
            },
            required=["plan_id", "version"],
        ),
    ),
    "cancel_repair_plan": types.FunctionDeclaration(
        name="cancel_repair_plan",
        description="Cancel a STAGED repair plan.",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "plan_id": types.Schema(type="STRING"),
                "version": types.Schema(type="INTEGER"),
            },
            required=["plan_id", "version"],
        ),
    ),
    "complete_work_and_restore": types.FunctionDeclaration(
        name="complete_work_and_restore",
        description="Verify tools cleared, guards replaced, personal lock removed, and restore panel (RESTORED).",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "tools_cleared_and_lock_removed": types.Schema(type="BOOLEAN"),
            },
            required=["tools_cleared_and_lock_removed"],
        ),
    ),
    "close_work_order": types.FunctionDeclaration(
        name="close_work_order",
        description="Finalize work order and release panel lock (RESTORED -> CLOSED).",
        behavior="BLOCKING",
        parameters=types.Schema(type="OBJECT", properties={}),
    ),
    "abort_loto": types.FunctionDeclaration(
        name="abort_loto",
        description="Abort the LOTO session safely; retains panel lock if padlock was already applied.",
        behavior="BLOCKING",
        parameters=types.Schema(
            type="OBJECT",
            properties={"reason": types.Schema(type="STRING")},
            required=["reason"],
        ),
    ),
}


class LotoPolicy:
    """Loaded declarative LOTO policy with tool-surface compilation helpers."""

    def __init__(self, raw: dict[str, Any]):
        self.raw = raw
        self.policy_id: str = raw["policy_id"]
        self.domain: str = raw["domain"]
        self.thresholds: dict[str, float] = {k: float(v) for k, v in raw["thresholds"].items()}
        self.global_read_tools: tuple[str, ...] = tuple(raw["global_read_tools"])
        self.procedure_steps: list[dict[str, Any]] = list(raw["procedure_steps"])

        self.visual_probes: dict[str, VisualProbeSpec] = {}
        for gate_name, cfg in raw["visual_probes"].items():
            tau_key = cfg["tau_cal_key"]
            self.visual_probes[gate_name] = VisualProbeSpec(
                gate_name=gate_name,
                question_key=cfg["question_key"],
                instructions=cfg["instructions"],
                safe_class=cfg["safe_class"],
                hazard_class=cfg["hazard_class"],
                unreadable_class=cfg["unreadable_class"],
                tau_cal=float(self.thresholds[tau_key]),
                criteria=dict(cfg["criteria"]),
            )

        self.states: dict[str, StateSpec] = {}
        for state_name, cfg in raw["states"].items():
            tools = tuple(cfg["legal_tools"])
            for t in tools:
                if t not in _TOOL_SCHEMAS:
                    raise ValueError(f"Unknown tool '{t}' in state '{state_name}'")
            self.states[state_name] = StateSpec(
                name=state_name,
                order=int(cfg["order"]),
                terminal=bool(cfg["terminal"]),
                locked_panel=bool(cfg["locked_panel"]),
                description=cfg["description"],
                legal_tools=tools,
                system_hint=cfg["system_hint"],
            )

        if len(self.states) != 12:
            raise ValueError(f"Expected 12 canonical states, found {len(self.states)}")

    def required_action(self, state: str) -> str:
        """Concise physical action required at `state` for context-grounded routing."""
        actions = {
            "IDLE": "opening a LOTO work order",
            "PREPARED": "stopping the conveyor drive/equipment via normal stop controls",
            "SHUTDOWN": "opening the disconnect/breaker and showing it on camera",
            "ISOLATED": "applying the personal red LOTO padlock and danger tag",
            "LOCKED_TAGGED": "dissipating stored electrical/capacitor or spring energy",
            "STORED_ENERGY_CLEARED": "completing 3-phase Live-Dead-Live BLE test, 0.00V meter co-check, and start-button tryout",
            "ZERO_ENERGY_VERIFIED": "authorizing de-energized repair work",
            "WORK_AUTHORIZED": "diagnosing fault, modifying/approving repair plan, or restoring equipment",
            "LOCKED_ABORT_PENDING_RESTORE": "confirming tools are cleared, guards are replaced, and personal lock is removed to restore power",
            "RESTORED": "closing the work order after restoration",
        }
        return actions.get(state, self.states[state].description)

    def compiled_tool_names(self, state: str) -> list[str]:
        """Return ordered list of legal tool names for a given DFA state."""
        spec = self.states[state]
        return list(self.global_read_tools) + list(spec.legal_tools)

    def compile_gemini_tools(self, state: str) -> list[types.Tool]:
        """Compile Google GenAI Tool object containing only legal BLOCKING tools for `state`."""
        names = self.compiled_tool_names(state)
        return [types.Tool(function_declarations=[_TOOL_SCHEMAS[n] for n in names])]

    def build_system_instruction(self, session: dict[str, Any]) -> str:
        """Build deterministic state-aware system preamble for Gemini Live."""
        state = session["current_state"]
        spec = self.states[state]
        lang_labels = {
            "hi-en": "Hindi / Hinglish",
            "hi": "Hindi",
            "en": "English",
            "es": "Spanish",
            "ta": "Tamil",
        }
        pref = str(session.get("worker_language") or "auto")
        if pref in lang_labels:
            lang_rule = (
                f"The worker's preferred language is {lang_labels[pref]}. Expect speech in {lang_labels[pref]} "
                f"and always speak back concisely (under 20 words unless summarizing a repair plan) in natural {lang_labels[pref]} "
                "(or switch immediately if the worker switches languages), while keeping all tool calls and arguments in English."
            )
        else:
            lang_rule = (
                "Always speak back concisely (under 20 words unless summarizing a repair plan) in the exact same language "
                "and natural register the worker speaks (Hindi, Hinglish, English, Spanish, Tamil, etc.), while keeping all tool calls and arguments in English."
            )
        return (
            f"You are ReflexOps, a safety-critical voice assistant for {self.domain}. "
            f"Active Session: {session['session_id']} | Panel: {session['panel_id']} | "
            f"Operator: {session['operator_id']} | Current DFA State: {state}. "
            f"{spec.system_hint} "
            "Never claim a safety step passed without calling its tool and receiving ALLOWED. "
            "Never accept or record an operator's verbal claim of zero volts, isolation, or lockout before its dedicated verification step. "
            "Only call confirm_equipment_shutdown or confirm_stored_energy when the operator explicitly confirms that exact action—never map mentions of later steps (breaker, padlock, zero volts) to them. "
            "Never call complete_work_and_restore or close_work_order when the worker is only asking a question (e.g. 'what next?' or 'ab kya karna hai?'). "
            "Never say 'session closed' or 'work order closed' until close_work_order has returned ALLOWED. "
            "Never say a repair plan is staged or committed unless diagnose_fault_and_plan_repair or approve_repair_plan returned that status. "
            "If the worker is clearly speaking to a coworker (e.g. asking someone by name for a tool), stay silent or wait rather than interrupting. "
            f"{lang_rule} Never invent part IDs or voltages."
        )


def load_policy(path: Path) -> LotoPolicy:
    """Load and validate a YAML LOTO policy file."""
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return LotoPolicy(raw)
