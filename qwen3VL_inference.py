# qwen3VL_inference.py
# Inference and evaluation execution for Qwen3-VL model series

import os
import gc
import re
import logging
import traceback
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

from eval_common import (
    vram_stats,
    flush_memory,
    cleanup_model_hf_cache,
    first_device,
    move_inputs_to_device,
    probe_total_frames,
    run_clip_evaluation_loop,
    run_full_video_evaluation_loop
)

log = logging.getLogger("qwen3vl_inference")

_frame_count_cache: dict[str, int | None] = {}
_batch_call_counter = 0


def _cached_probe_total_frames(video_path: str) -> int | None:
    if video_path not in _frame_count_cache:
        _frame_count_cache[video_path] = probe_total_frames(video_path)
    return _frame_count_cache[video_path]


def _align_even_frames(n: int) -> int:
    """Floor-align frame count to an even multiple of qwen_vl_utils FRAME_FACTOR=2."""
    return max(2, (int(n) // 2) * 2)


def _clean_response_text(text: str) -> str:
    cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.DOTALL)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1]
    return cleaned.strip()


def _build_message(video_path: str, question_text: str, nframes: int, max_pixels: int, min_pixels: int) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "min_pixels": min(min_pixels, max_pixels),
                    "max_pixels": max_pixels,
                    "nframes": nframes
                },
                {
                    "type": "text",
                    "text": question_text
                }
            ]
        }
    ]


def build_inputs(
    processor,
    video_path: str,
    question_text: str,
    max_frames: int,
    max_pixels: int,
    min_pixels: int,
    primary_device: torch.device
) -> dict:
    """Constructs tokenized multimodal inputs for Qwen3-VL using process_vision_info."""
    messages = _build_message(video_path, question_text, max_frames, max_pixels, min_pixels)

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt"
    )

    inputs = move_inputs_to_device(inputs, primary_device)
    return inputs


def build_batch_inputs(
    processor,
    items: list[dict],
    max_frames: int,
    max_pixels: int,
    min_pixels: int,
    primary_device: torch.device
) -> dict:
    """Constructs left-padded batched multimodal inputs for Qwen3-VL."""
    texts = []
    all_images = []
    all_videos = []

    for item in items:
        video_path = item["video_path"]
        question_text = item["question_text"]
        probed_total = _cached_probe_total_frames(video_path)
        effective_frames = (
            min(max_frames, probed_total)
            if probed_total and probed_total > 0
            else max_frames
        )
        effective_frames = _align_even_frames(effective_frames)

        messages = _build_message(video_path, question_text, effective_frames, max_pixels, min_pixels)
        texts.append(
            processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        )
        img_in, vid_in = process_vision_info(messages)
        if img_in:
            all_images.extend(img_in)
        if vid_in:
            all_videos.extend(vid_in)

    proc_kwargs = {
        "text": texts,
        "padding": True,
        "return_tensors": "pt",
    }
    if all_images:
        proc_kwargs["images"] = all_images
    if all_videos:
        proc_kwargs["videos"] = all_videos

    inputs = processor(**proc_kwargs)
    return move_inputs_to_device(inputs, primary_device)


def run_qwen3vl_generation(
    model,
    processor,
    video_path: str,
    question_text: str,
    max_frames: int,
    max_pixels: int,
    min_pixels: int,
    max_new_tokens: int,
    temperature: float,
    primary_device: torch.device,
    log_id: str
) -> str | None:
    """Runs single-item generation with progressive frame-count retry on OOM or short-video errors."""
    model_response = None

    effective_max = _align_even_frames(max_frames)
    probed_total = _cached_probe_total_frames(video_path)
    if probed_total and probed_total > 0 and max_frames > probed_total:
        capped = _align_even_frames(probed_total)
        log.info(
            f"{log_id} — Video has {probed_total} total frames, fewer than requested "
            f"{max_frames}. Capping nframes to {capped} (even-aligned) for this clip only."
        )
        effective_max = capped

    retry_frames = []
    f = effective_max
    while f >= 2:
        ef = _align_even_frames(f)
        if not retry_frames or retry_frames[-1] != ef:
            retry_frames.append(ef)
        if ef <= 2:
            break
        f = ef // 2
    if not retry_frames:
        retry_frames = [2]

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id

    for attempt_frames in retry_frames:
        if attempt_frames != effective_max:
            log.warning(f"{log_id} — Retry with {attempt_frames} frames (was {effective_max}).")

        try:
            inputs = build_inputs(
                processor=processor,
                video_path=video_path,
                question_text=question_text,
                max_frames=attempt_frames,
                max_pixels=max_pixels,
                min_pixels=min_pixels,
                primary_device=primary_device
            )
            input_len = inputs["input_ids"].shape[1]

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=temperature if temperature > 0.0 else None,
                    top_p=0.8 if temperature > 0.0 else None,
                    top_k=20 if temperature > 0.0 else None,
                    min_p=0.0 if temperature > 0.0 else None,
                    repetition_penalty=1.05,
                    use_cache=True,
                    eos_token_id=[151645, 151643],
                    pad_token_id=pad_token_id
                )

            generated_ids = output_ids[:, input_len:]
            decoded = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]
            model_response = _clean_response_text(decoded)

            del inputs, output_ids, generated_ids
            break
        except torch.cuda.OutOfMemoryError as e:
            log.error(f"{log_id} — CUDA OOM (frames={attempt_frames}): {e} | {vram_stats()}")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ValueError as e:
            if "nframes" in str(e):
                log.warning(f"{log_id} — Frame count too high for video (frames={attempt_frames}): {e}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                log.error(f"{log_id} — Generation error: {e}\n{traceback.format_exc()}")
                break
        except Exception as e:
            log.error(f"{log_id} — Generation error: {e}\n{traceback.format_exc()}")
            break

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model_response


def run_qwen3vl_batch_generation(
    model,
    processor,
    items: list[dict],
    max_frames: int,
    max_pixels: int,
    min_pixels: int,
    max_new_tokens: int,
    temperature: float,
    primary_device: torch.device,
) -> list[str | None]:
    """Runs batched left-padded generation with automatic per-item fallback on OOM or error."""
    global _batch_call_counter
    if len(items) == 1:
        item = items[0]
        return [
            run_qwen3vl_generation(
                model=model,
                processor=processor,
                video_path=item["video_path"],
                question_text=item["question_text"],
                max_frames=max_frames,
                max_pixels=max_pixels,
                min_pixels=min_pixels,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                primary_device=primary_device,
                log_id=f"clip/{item.get('record_id', 'item')}",
            )
        ]

    tokenizer = processor.tokenizer
    prev_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id

    ids_label = ",".join(str(x.get("record_id", "?")) for x in items)
    inputs = None
    output_ids = None
    generated_ids = None
    try:
        inputs = build_batch_inputs(
            processor=processor,
            items=items,
            max_frames=max_frames,
            max_pixels=max_pixels,
            min_pixels=min_pixels,
            primary_device=primary_device,
        )
        input_len = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=temperature if temperature > 0.0 else None,
                top_p=0.8 if temperature > 0.0 else None,
                top_k=20 if temperature > 0.0 else None,
                min_p=0.0 if temperature > 0.0 else None,
                repetition_penalty=1.05,
                use_cache=True,
                eos_token_id=[151645, 151643],
                pad_token_id=pad_token_id,
            )

        generated_ids = output_ids[:, input_len:]
        decoded_list = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        results = [_clean_response_text(txt) for txt in decoded_list]
        _batch_call_counter += 1
        return results
    except (torch.cuda.OutOfMemoryError, ValueError, Exception) as e:
        kind = "OOM" if isinstance(e, torch.cuda.OutOfMemoryError) else type(e).__name__
        log.warning(
            f"batch[{ids_label}] — {kind} in batched generation ({e}) | "
            f"{vram_stats()} — falling back to single-item generation."
        )
        del inputs, output_ids, generated_ids
        inputs = output_ids = generated_ids = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return [
            run_qwen3vl_generation(
                model=model,
                processor=processor,
                video_path=item["video_path"],
                question_text=item["question_text"],
                max_frames=max_frames,
                max_pixels=max_pixels,
                min_pixels=min_pixels,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                primary_device=primary_device,
                log_id=f"clip/{item.get('record_id', 'item')}",
            )
            for item in items
        ]
    finally:
        tokenizer.padding_side = prev_padding_side
        if inputs is not None:
            del inputs
        if output_ids is not None:
            del output_ids
        if generated_ids is not None:
            del generated_ids
        if _batch_call_counter > 0 and _batch_call_counter % 10 == 0:
            gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run(args, records: dict, judge) -> dict:
    """Main runner for Qwen3-VL inference called by main.py."""
    if args.mode == "judge":
        log.info("Mode 'judge' is active. Skipping model initialization for Qwen3-VL.")
        return {}

    quant_config = None
    if args.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True
        )
    elif args.load_in_8bit:
        quant_config = BitsAndBytesConfig(load_in_8bit=True)

    n_gpus = torch.cuda.device_count()
    max_memory = None
    if args.gpu_memory_budget and n_gpus > 0:
        max_memory = {i: args.gpu_memory_budget for i in range(n_gpus)}
        log.info(f"Loading Qwen3-VL with max_memory={max_memory}")

    log.info(f"Loading Qwen3-VL processor: {args.model_id}")
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)

    batch_size = max(1, int(getattr(args, "batch_size", 1) or 1))
    if batch_size > 1:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
        log.info(f"Clip-level batched inference enabled: batch_size={batch_size} (left padding).")

    load_kwargs = {
        "quantization_config": quant_config,
        "device_map": "auto",
        "max_memory": max_memory,
        "torch_dtype": torch.float16,
        "attn_implementation": getattr(args, "attn_implementation", "sdpa"),
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }
    if (
        os.environ.get("DISABLE_HF_KERNELS", "1") == "1"
        and hasattr(Qwen3VLForConditionalGeneration, "set_use_kernels")
    ):
        load_kwargs["use_kernels"] = False

    log.info(f"Loading Qwen3-VL model: {args.model_id}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model_id, **load_kwargs)
    log.info(
        f"Using attention implementation: {getattr(args, 'attn_implementation', 'sdpa')} | "
        f"max_new_tokens={args.max_new_tokens} | use_kernels={load_kwargs.get('use_kernels', 'default')}"
    )
    model.eval()

    primary_device = first_device(model)
    log.info(f"Primary model device determined: {primary_device}")

    hf_map = getattr(model, "hf_device_map", {})
    if hf_map:
        gpu_counts = {}
        for dev in hf_map.values():
            gpu_counts[str(dev)] = gpu_counts.get(str(dev), 0) + 1
        log.info(f"Layer distribution: {gpu_counts}")

    log.info(f"VRAM after model load: {vram_stats()}")

    def generate_fn(video_path: str, question_text: str, log_id: str) -> str | None:
        return run_qwen3vl_generation(
            model=model,
            processor=processor,
            video_path=video_path,
            question_text=question_text,
            max_frames=args.max_frames,
            max_pixels=args.max_pixels,
            min_pixels=args.min_pixels,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            primary_device=primary_device,
            log_id=log_id
        )

    def generate_batch_fn(items: list[dict]) -> list[str | None]:
        return run_qwen3vl_batch_generation(
            model=model,
            processor=processor,
            items=items,
            max_frames=args.max_frames,
            max_pixels=args.max_pixels,
            min_pixels=args.min_pixels,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            primary_device=primary_device,
        )

    summaries = {}

    if args.data_level in ("clip", "both"):
        log.info("Starting clip-level Qwen3-VL evaluation...")
        clip_records = records.get("clip", [])
        if clip_records:
            summaries["clip"] = run_clip_evaluation_loop(
                generate_fn=generate_fn,
                records=clip_records,
                judge=judge,
                output_dir=args.output_dir,
                tag=f"{args.tag}_clip",
                args=args,
                logger=log,
                generate_batch_fn=generate_batch_fn if batch_size > 1 else None,
            )
        else:
            log.warning("No clip-level records loaded.")

    if args.data_level in ("full", "both"):
        log.info("Starting full-video Qwen3-VL evaluation (batch_size=1 for T4 VRAM safety)...")
        full_records = records.get("full", [])
        if full_records:
            summaries["full"] = run_full_video_evaluation_loop(
                generate_fn=generate_fn,
                records=full_records,
                judge=judge,
                output_dir=args.output_dir,
                tag=f"{args.tag}_full",
                args=args,
                logger=log
            )
        else:
            log.warning("No full-video records loaded.")

    flush_memory(model, processor)
    if getattr(args, "cleanup_hf_cache", False):
        cleanup_model_hf_cache(args.model_id, logger=log)
    return summaries
