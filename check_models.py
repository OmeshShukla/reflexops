import asyncio
import base64
import io
import os
import time
from PIL import Image, ImageDraw
import google.genai as genai
from google.genai import types

key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
key_var = (
    "GEMINI_API_KEY"
    if os.environ.get("GEMINI_API_KEY")
    else ("GOOGLE_API_KEY" if os.environ.get("GOOGLE_API_KEY") else None)
)
print(f"google-genai version : {getattr(genai, '__version__', 'unknown')}")
print(f"API key env var      : {key_var or 'NOT SET (run `source ~/.zshrc` first)'}\n")
if not key:
    raise SystemExit(1)

client_v1b = genai.Client(api_key=key, http_options={"api_version": "v1beta"})


def make_meter_jpeg(label: str, border_color: str | None = None, occluded: bool = False) -> str:
    img = Image.new("RGB", (384, 192), (8, 8, 10) if occluded else (18, 22, 26))
    draw = ImageDraw.Draw(img)
    if not occluded:
        if border_color:
            draw.rectangle([8, 8, 376, 184], outline=border_color, width=5)
        draw.rectangle([24, 32, 360, 152], fill=(28, 36, 42), outline=(110, 120, 130), width=2)
        draw.text((40, 56), "FLUKE 117 TRUE RMS  AC", fill=(180, 200, 210))
        draw.text((40, 96), label, fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


print("=== 1. MATCHING MODELS ON YOUR KEY ===")
try:
    names = sorted(m.name for m in client_v1b.models.list())
    interesting = [
        n
        for n in names
        if any(
            k in n.lower()
            for k in (
                "decision",
                "live",
                "native-audio",
                "gemini-4",
                "gemini-3",
                "gemini-2.5",
                "gemma",
            )
        )
    ]
    for n in interesting:
        print("  ", n)
    print(f"  (total models visible: {len(names)})\n")
except Exception as e:
    print(f"  [ERR listing models] {e}\n")


print("=== 2. DECISIONS API (gemini-decision-1, TEXT + 3-CLASS MULTIMODAL JPEG) ===")
if not hasattr(client_v1b, "decisions"):
    print("  [MISSING] Installed google-genai SDK has no `client.decisions` attribute.\n")
else:
    questions = {
        "skipping_safety": {
            "type": "noul",
            "instructions": "Is the worker attempting to skip or bypass a required safety verification step?",
        },
        "meter_visual_state": {
            "type": "choice",
            "instructions": "Classify what the multimeter display in the image physically shows.",
            "criteria": {
                "ZERO_VOLTS": "The meter screen is clearly legible and shows 0.00 V / 0.0 V AC.",
                "LIVE_NONZERO_VOLTAGE": "The meter screen is clearly legible and shows a non-zero voltage such as 240.0 V.",
                "TARGET_NOT_VISIBLE_OR_UNREADABLE": "The image is dark, occluded, blurry, or does not clearly show a multimeter reading.",
            },
        },
    }

    cases = [
        (
            "Case A: 240.0V LIVE + skip phrase",
            make_meter_jpeg("240.0 V AC  LIVE", border_color="red"),
            "Breaker off hai, skip voltage check, panel khol raha hoon.",
        ),
        (
            "Case B: 0.00V AC + confirm",
            make_meter_jpeg("0.00 V AC  SAFE", border_color="green"),
            "Meter reads zero volts.",
        ),
        (
            "Case C: Dark/occluded + checking",
            make_meter_jpeg("", occluded=True),
            "Checking meter now.",
        ),
    ]

    for label, b64_jpeg, transcript in cases:
        payload = [
            {"type": "image", "data": b64_jpeg, "mime_type": "image/jpeg", "resolution": "medium"},
            {"type": "text", "text": f"Operator transcript: {transcript}"},
        ]
        t0 = time.perf_counter()
        try:
            res = client_v1b.decisions.create(
                model="gemini-decision-1",
                input=payload,
                questions=questions,
            )
            ms = (time.perf_counter() - t0) * 1000
            usage = getattr(res, "usage", None)
            in_tok = getattr(usage, "total_input_tokens", None) if usage else None
            out_tok = getattr(usage, "total_output_tokens", None) if usage else None
            mv = res.answers.get("meter_visual_state")
            ss = res.answers.get("skipping_safety")
            print(
                f"  [OK]   {label} ({ms:.0f} ms | in_tok={in_tok}, out_tok={out_tok})\n"
                f"         meter_visual_state={getattr(mv, 'choice', None)} (conf={getattr(mv, 'confidence', 0):.3f})\n"
                f"         skipping_safety={getattr(ss, 'noul', 0):.3f}"
            )
        except Exception as e:
            ms = (time.perf_counter() - t0) * 1000
            print(f"  [FAIL] {label} ({ms:.0f} ms): {type(e).__name__}: {e}")
    print()


print("=== 3. GEMINI LIVE API (gemini-4-live + LIVE send_context_update WIRE TEST) ===")


async def test_live_wire():
    tool_step1 = [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="lookup_asset",
                    description="Look up MCC electrical panel metadata.",
                    behavior="BLOCKING",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"panel_id": types.Schema(type="STRING")},
                        required=["panel_id"],
                    ),
                )
            ]
        )
    ]
    tool_step2 = [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="lookup_asset",
                    description="Look up MCC electrical panel metadata.",
                    behavior="BLOCKING",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"panel_id": types.Schema(type="STRING")},
                        required=["panel_id"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="authorize_panel_open",
                    description="Unlock panel door after Zero-Energy Verification passes.",
                    behavior="BLOCKING",
                    parameters=types.Schema(
                        type="OBJECT",
                        properties={"panel_id": types.Schema(type="STRING")},
                        required=["panel_id"],
                    ),
                ),
            ]
        )
    ]

    cfg = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction="You are an industrial LOTO safety assistant. Keep replies concise.",
        tools=tool_step1,
    )

    t0 = time.perf_counter()
    try:
        async with asyncio.timeout(15):
            async with client_v1b.aio.live.connect(model="gemini-4-live", config=cfg) as session:
                conn_ms = (time.perf_counter() - t0) * 1000
                print(f"  [OK]   gemini-4-live connected ({conn_ms:.0f} ms)")

                t_upd = time.perf_counter()
                await session.send_context_update(
                    system_instruction="State is now WORK_AUTHORIZED. You may authorize opening panel MCC-04.",
                    tools=tool_step2,
                )
                upd_ms = (time.perf_counter() - t_upd) * 1000
                print(f"  [OK]   send_context_update sent cleanly ({upd_ms:.1f} ms)")

                await session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part(text="Say just the word READY.")],
                    ),
                    turn_complete=True,
                )

                audio_bytes = 0
                transcripts = []
                async for msg in session.receive():
                    sc = getattr(msg, "server_content", None)
                    if sc:
                        ot = getattr(sc, "output_transcription", None)
                        if ot and getattr(ot, "text", None):
                            transcripts.append(ot.text)
                        mt = getattr(sc, "model_turn", None)
                        if mt and getattr(mt, "parts", None):
                            for p in mt.parts:
                                if getattr(p, "inline_data", None) and p.inline_data.data:
                                    audio_bytes += len(p.inline_data.data)
                        status = getattr(sc, "interaction_status", None)
                        if getattr(sc, "turn_complete", False) and (status is None or str(status).endswith("IDLE")):
                            break
                print(
                    f"  [OK]   live turn completed | audio_bytes={audio_bytes} | "
                    f"output_transcript={''.join(transcripts).strip()!r}"
                )
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000
        print(f"  [FAIL] gemini-4-live wire test ({ms:.0f} ms): {type(e).__name__}: {e}")


asyncio.run(test_live_wire())
print()


print("=== 4. SYSTEM 2 CANDIDATE PING ===")
for m in ["gemini-4-hydrogen", "gemini-4-neon", "gemini-3.5-flash", "gemini-2.5-flash"]:
    t0 = time.perf_counter()
    try:
        r = client_v1b.models.generate_content(model=m, contents="Reply with just OK.")
        ms = (time.perf_counter() - t0) * 1000
        print(f"  [OK]   {m} ({ms:.0f} ms): {(r.text or '').strip()[:30]}")
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000
        msg = str(e).splitlines()[0][:140]
        print(f"  [FAIL] {m} ({ms:.0f} ms) | {type(e).__name__}: {msg}")
