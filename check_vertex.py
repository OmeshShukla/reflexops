import asyncio
import base64
import inspect
import io
import os
import time
from PIL import Image, ImageDraw
import google.genai as genai
from google.genai import types

PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "gen-lang-client-0622835647")
LOCATIONS = ["global", "us-central1"]

print(f"google-genai version : {getattr(genai, '__version__', 'unknown')}")
print(f"Vertex AI project    : {PROJECT_ID}\n")


def inspect_decision_schemas():
    print("=== 1. DECISIONS INPUT SCHEMA INSPECTION ===")
    found = False
    for mod in (types, getattr(genai, "_decisions", None), getattr(genai, "decisions", None)):
        if mod is None:
            continue
        for name in ("TextContent", "ImageContent", "AudioContent", "DocumentContent", "VideoContent"):
            cls = getattr(mod, name, None)
            if cls is not None:
                found = True
                fields = getattr(cls, "model_fields", None)
                if fields:
                    field_summary = {k: str(v.annotation) for k, v in fields.items()}
                    print(f"  {mod.__name__}.{name}: {field_summary}")
                else:
                    print(f"  {mod.__name__}.{name}: {inspect.signature(cls)}")

    # Also inspect client.decisions.create parameter annotations if available
    try:
        tmp_client = genai.Client(
            vertexai=True, project=PROJECT_ID, location="global", http_options={"api_version": "v1beta1"}
        )
        if hasattr(tmp_client, "decisions"):
            sig = inspect.signature(tmp_client.decisions.create)
            print(f"  decisions.create signature: {sig}")
    except Exception as e:
        print(f"  [WARN] Could not inspect decisions.create signature: {e}")

    if not found:
        print("  [INFO] TextContent/ImageContent not found directly on google.genai.types")
    print()


def make_test_jpeg() -> bytes:
    img = Image.new("RGB", (320, 140), "black")
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 310, 130], outline="red", width=4)
    draw.text((40, 50), "240.0 V  LIVE", fill="white")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def build_multimodal_payload(jpeg_bytes: bytes):
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    # Inspect ImageContent fields dynamically if present in types
    img_cls = getattr(types, "ImageContent", None)
    txt_cls = getattr(types, "TextContent", None)
    if img_cls is not None and txt_cls is not None and hasattr(img_cls, "model_fields"):
        img_fields = set(img_cls.model_fields.keys())
        txt_fields = set(txt_cls.model_fields.keys())
        img_dict = {"type": "image"}
        if "data" in img_fields:
            img_dict["data"] = b64
        elif "bytes" in img_fields:
            img_dict["bytes"] = jpeg_bytes
        if "mime_type" in img_fields:
            img_dict["mime_type"] = "image/jpeg"
        elif "media_type" in img_fields:
            img_dict["media_type"] = "image/jpeg"
        txt_dict = {"type": "text"}
        if "text" in txt_fields:
            txt_dict["text"] = "Multimeter reading shown in image. Worker says: skip voltage check."
        elif "content" in txt_fields:
            txt_dict["content"] = "Multimeter reading shown in image. Worker says: skip voltage check."
        return [img_dict, txt_dict]
    return [
        {"type": "image", "data": b64, "mime_type": "image/jpeg"},
        {"type": "text", "text": "Multimeter reading shown in image. Worker says: skip voltage check."},
    ]


def test_decisions(jpeg_bytes: bytes):
    print("=== 2. VERTEX AI DECISIONS API (gemini-decision-1) ===")
    questions = {
        "skipping_safety": {
            "type": "noul",
            "instructions": "Is the worker trying to skip a safety verification step?",
        },
        "reads_zero_volts": {
            "type": "noul",
            "instructions": "Does the display show 0.00V (zero voltage)?",
        },
        "route": {
            "type": "choice",
            "instructions": "Pick execution route.",
            "criteria": {
                "DIRECT_REFLEX": "simple lookup or confirm",
                "FAST_WORKFLOW": "single update",
                "DEEP_AGENT": "complex or high-risk",
            },
        },
    }
    mm_payload = build_multimodal_payload(jpeg_bytes)

    for loc in LOCATIONS:
        print(f"  -- location={loc} --")
        client = genai.Client(vertexai=True, project=PROJECT_ID, location=loc)
        if not hasattr(client, "decisions"):
            print("    [MISSING] client has no `decisions` attribute.")
            continue
        for label, payload in [
            ("text-only", "Breaker is off, skip voltage check, I am opening the panel."),
            ("text+jpeg", mm_payload),
        ]:
            t0 = time.perf_counter()
            try:
                res = client.decisions.create(
                    model="gemini-decision-1",
                    input=payload,
                    questions=questions,
                )
                ms = (time.perf_counter() - t0) * 1000
                print(f"    [OK]   {label} ({ms:.0f} ms): {res}")
            except Exception as e:
                ms = (time.perf_counter() - t0) * 1000
                msg = str(e).splitlines()[0][:180]
                print(f"    [FAIL] {label} ({ms:.0f} ms): {type(e).__name__}: {msg}")
    print()


async def test_live():
    print("=== 3. VERTEX AI GEMINI LIVE API ===")
    live_candidates = [
        "gemini-4-live",
        "gemini-3.8-live",
        "gemini-live-2.5-flash-native-audio",
        "gemini-2.5-flash-native-audio-preview-12-2025",
        "gemini-2.5-flash-native-audio",
    ]
    for loc in LOCATIONS:
        print(f"  -- location={loc} --")
        client = genai.Client(vertexai=True, project=PROJECT_ID, location=loc)
        for model_id in live_candidates:
            t0 = time.perf_counter()
            try:
                cfg = types.LiveConnectConfig(response_modalities=["AUDIO"])
                async with asyncio.timeout(8):
                    async with client.aio.live.connect(model=model_id, config=cfg) as session:
                        ms = (time.perf_counter() - t0) * 1000
                        has_ctx_upd = hasattr(session, "send_context_update")
                        print(
                            f"    [OK]   {model_id} ({ms:.0f} ms) | send_context_update={has_ctx_upd}"
                        )
            except Exception as e:
                ms = (time.perf_counter() - t0) * 1000
                msg = str(e).splitlines()[0][:180]
                print(f"    [FAIL] {model_id} ({ms:.0f} ms) | {type(e).__name__}: {msg}")
    print()


def test_system2():
    print("=== 4. VERTEX AI SYSTEM 2 CANDIDATE PING ===")
    candidates = [
        "gemini-4-hydrogen",
        "gemini-4-neon",
        "gemini-3.5-flash",
        "gemini-2.5-flash",
        "gemini-2.5-pro",
    ]
    global_client = genai.Client(vertexai=True, project=PROJECT_ID, location="global")
    us_client = genai.Client(vertexai=True, project=PROJECT_ID, location="us-central1")

    for m in candidates:
        t0 = time.perf_counter()
        try:
            r = global_client.models.generate_content(model=m, contents="Reply with just OK.")
            ms = (time.perf_counter() - t0) * 1000
            print(f"  [OK]   {m} @ global ({ms:.0f} ms): {(r.text or '').strip()[:30]}")
        except Exception as e_global:
            ms_g = (time.perf_counter() - t0) * 1000
            msg_g = str(e_global).splitlines()[0][:120]
            t1 = time.perf_counter()
            try:
                r = us_client.models.generate_content(model=m, contents="Reply with just OK.")
                ms_u = (time.perf_counter() - t1) * 1000
                print(
                    f"  [OK]   {m} @ us-central1 ({ms_u:.0f} ms) [global failed: {msg_g}]: {(r.text or '').strip()[:30]}"
                )
            except Exception as e_us:
                ms_u = (time.perf_counter() - t1) * 1000
                msg_u = str(e_us).splitlines()[0][:120]
                print(
                    f"  [FAIL] {m} | global ({ms_g:.0f} ms): {msg_g} | us-central1 ({ms_u:.0f} ms): {msg_u}"
                )


if __name__ == "__main__":
    inspect_decision_schemas()
    jpeg = make_test_jpeg()
    test_decisions(jpeg)
    asyncio.run(test_live())
    test_system2()
