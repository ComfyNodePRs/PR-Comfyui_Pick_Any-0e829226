"""
ADV Pick Any Chooser
-------------------
Standalone ComfyUI chooser nodes for images, audio, and text.
"""

import random
import uuid
import wave
import torch
import torch.nn.functional as F
from comfy import model_management as mm
from threading import Event
from nodes import PreviewImage
from server import PromptServer
from aiohttp import web


# Minimal chooser state and endpoint
class ChooserCancelled(Exception):
    pass


def get_chooser_cache():
    if not hasattr(PromptServer.instance, "_adv_chooser_node"):
        PromptServer.instance._adv_chooser_node = {}
    return PromptServer.instance._adv_chooser_node


def resolve_cached_node_id(raw_id):
    node_data = get_chooser_cache()
    if raw_id in node_data:
        return raw_id
    raw_text = str(raw_id or "")
    if not raw_text:
        return None
    raw_tail = raw_text.split(":")[-1].split(".")[-1]
    for key in node_data.keys():
        key_text = str(key)
        key_tail = key_text.split(":")[-1].split(".")[-1]
        if key_tail == raw_tail:
            return key
        if raw_text == key_text:
            return key
        if raw_text and key_text and (raw_text in key_text or key_text in raw_text):
            return key
    return None


def cleanup_session_data(node_id):
    node_data = get_chooser_cache()
    if node_id in node_data:
        session_keys = ["event", "selected", "images", "audios", "texts", "audio_token", "audio_files", "total_count", "cancelled", "edited_texts"]
        for key in session_keys:
            node_data[node_id].pop(key, None)


def blank_image():
    return torch.zeros(1, 1, 1, 3)


def blank_audio():
    return {"waveform": torch.zeros(1, 1, 1), "sample_rate": 44100}


def flatten_items(items):
    flattened = []
    for item in items or []:
        if isinstance(item, (list, tuple)):
            flattened.extend(flatten_items(item))
        elif item is not None:
            flattened.append(item)
    return flattened


def split_audio_batches(audios):
    result = []
    for audio in flatten_items(audios):
        if not isinstance(audio, dict) or "waveform" not in audio:
            continue
        waveform = audio["waveform"]
        if not isinstance(waveform, torch.Tensor):
            continue
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)
        if waveform.dim() != 3:
            continue
        for index in range(waveform.shape[0]):
            result.append({
                **audio,
                "waveform": waveform[index:index + 1].detach().cpu(),
                "sample_rate": int(audio.get("sample_rate", 44100)),
            })
    return result


def normalize_texts(texts):
    return [str(item) for item in flatten_items(texts)]


def normalize_images(images):
    def _coerce_to_4d(image_tensor):
        if not isinstance(image_tensor, torch.Tensor):
            return None
        t = image_tensor
        # Some graph/list paths can add leading singleton dims; strip them.
        while t.dim() > 4 and t.shape[0] == 1:
            t = t.squeeze(0)
        if t.dim() == 3:
            t = t.unsqueeze(0)
        if t.dim() != 4:
            return None
        return t

    tensors = []
    for item in flatten_items(images):
        t = _coerce_to_4d(item)
        if t is None:
            continue
        for i in range(t.shape[0]):
            tensors.append(t[i:i + 1])
    return tensors


def audio_to_wav_bytes(audio):
    waveform = audio.get("waveform")
    if waveform is None:
        return b""
    if waveform.dim() == 3:
        waveform = waveform[0]
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    sample_rate = int(audio.get("sample_rate", 44100))
    pcm = waveform.detach().cpu().float().clamp(-1.0, 1.0)
    pcm = (pcm * 32767.0).to(torch.int16)
    pcm = pcm.transpose(0, 1).contiguous().numpy()

    import io
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(int(pcm.shape[1]))
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


def prepare_audio_payload(node_id, audios):
    token = str(uuid.uuid4())
    audio_files = []
    payload = []
    for index, audio in enumerate(audios):
        try:
            wav_bytes = audio_to_wav_bytes(audio)
        except Exception:
            wav_bytes = b""
        audio_files.append(wav_bytes)
        payload.append({
            "index": index,
            "url": f"/adv/chooser_audio?node_id={node_id}&token={token}&index={index}",
            "sample_rate": int(audio.get("sample_rate", 44100)) if isinstance(audio, dict) else 44100,
        })
    return token, audio_files, payload


def image_result(images, indices):
    valid_indices = [idx for idx in indices if 0 <= idx < len(images)]
    if valid_indices:
        selected_images = [images[idx] for idx in valid_indices]
        try:
            return torch.cat(selected_images, dim=0)
        except Exception:
            return selected_images[0]
    return images[0] if len(images) > 0 else blank_image()


def save_image_list(preview_node, image_list, prompt, pnginfo):
    urls = []
    for image in image_list:
        result = preview_node.save_images(images=image, prompt=prompt, extra_pnginfo=pnginfo)
        urls.extend(result.get("ui", {}).get("images", []))
    return urls


def wait_for_chooser(id, items, mode, media_type, period=0.1, max_wait_seconds=180):
    try:
        node_data = get_chooser_cache()
        if media_type == "image":
            if isinstance(items, torch.Tensor):
                items = [items[i:i + 1, ...] for i in range(items.shape[0])]
            elif not isinstance(items, list):
                items = []

        if media_type == "image" and mode == "Keep Last Selection":
            if id in node_data and "last_selection" in node_data[id]:
                last_selection = node_data[id]["last_selection"]
                if last_selection and len(last_selection) > 0:
                    valid_indices = [idx for idx in last_selection if 0 <= idx < len(items)]
                    if valid_indices:
                        try:
                            PromptServer.instance.send_sync(
                                "adv-image-keep-selection",
                                {"id": id, "selected": valid_indices},
                            )
                        except Exception:
                            pass
                        cleanup_session_data(id)
                        return {"result": (image_result(items, valid_indices), blank_audio(), "")}

        existing_node_info = node_data.get(id, {})
        if id in node_data:
            del node_data[id]

        event = Event()
        mixed_images = items.get("images", []) if media_type == "mixed" and isinstance(items, dict) else []
        mixed_audios = items.get("audios", []) if media_type == "mixed" and isinstance(items, dict) else []
        mixed_texts = items.get("texts", []) if media_type == "mixed" and isinstance(items, dict) else []
        node_data[id] = {
            "event": event,
            "images": items if media_type == "image" else mixed_images,
            "audios": items if media_type == "audio" else mixed_audios,
            "texts": items if media_type == "text" else mixed_texts,
            "media_type": media_type,
            "audio_token": existing_node_info.get("audio_token"),
            "audio_files": existing_node_info.get("audio_files", []),
            "selected": None,
            "edited_texts": None,
            "total_count": len(items) if not isinstance(items, dict) else 0,
            "cancelled": False,
        }

        import time
        started_at = time.time()
        while id in node_data:
            node_info = node_data[id]
            if node_info.get("cancelled", False):
                cleanup_session_data(id)
                raise ChooserCancelled("Manual selection cancelled")

            if "selected" in node_info and node_info["selected"] is not None:
                break

            if time.time() - started_at >= max_wait_seconds:
                cleanup_session_data(id)
                break

            time.sleep(period)

        if id in node_data:
            node_info = node_data[id]
            selected_indices = node_info.get("selected")
            if media_type == "mixed":
                selected = selected_indices if isinstance(selected_indices, dict) else {}
                edited_texts = node_info.get("edited_texts") or (items.get("texts") if isinstance(items, dict) else [])
                images = items.get("images") if isinstance(items, dict) else []
                audios = items.get("audios") if isinstance(items, dict) else []
                texts = items.get("texts") if isinstance(items, dict) else []

                out_image = blank_image()
                out_audio = blank_audio()
                out_text = ""

                image_idx = selected.get("image")
                if isinstance(image_idx, int) and 0 <= image_idx < len(images):
                    out_image = images[image_idx]
                elif len(images) > 0:
                    out_image = images[0]

                audio_idx = selected.get("audio")
                if isinstance(audio_idx, int) and 0 <= audio_idx < len(audios):
                    out_audio = audios[audio_idx]
                elif len(audios) > 0:
                    out_audio = audios[0]

                text_idx = selected.get("text")
                if isinstance(text_idx, int) and 0 <= text_idx < len(texts):
                    if isinstance(edited_texts, list) and text_idx < len(edited_texts):
                        out_text = str(edited_texts[text_idx])
                    else:
                        out_text = str(texts[text_idx])
                elif len(texts) > 0:
                    out_text = str(texts[0])

                cleanup_session_data(id)
                return {"result": (out_image, out_audio, out_text)}

            if selected_indices is not None and len(selected_indices) > 0:
                valid_indices = [idx for idx in selected_indices if 0 <= idx < len(items)]
                if valid_indices:
                    node_data[id]["last_selection"] = valid_indices
                    edited_texts = node_info.get("edited_texts") or items
                    if media_type == "text" and len(edited_texts) < len(items):
                        edited_texts = items
                    cleanup_session_data(id)
                    if media_type == "image":
                        return {"result": (image_result(items, valid_indices), blank_audio(), "")}
                    if media_type == "audio":
                        return {"result": (blank_image(), items[valid_indices[0]], "")}
                    if media_type == "text":
                        return {"result": (blank_image(), blank_audio(), str(edited_texts[valid_indices[0]]))}
                cleanup_session_data(id)
                return {"result": (items[0] if media_type == "image" and len(items) > 0 else blank_image(), blank_audio(), str(items[0]) if media_type == "text" and len(items) > 0 else "")}
            else:
                cleanup_session_data(id)
                return {"result": (items[0] if media_type == "image" and len(items) > 0 else blank_image(), items[0] if media_type == "audio" and len(items) > 0 else blank_audio(), str(items[0]) if media_type == "text" and len(items) > 0 else "")}
        else:
            return {"result": (items[0] if media_type == "image" and len(items) > 0 else blank_image(), items[0] if media_type == "audio" and len(items) > 0 else blank_audio(), str(items[0]) if media_type == "text" and len(items) > 0 else "")}

    except ChooserCancelled:
        raise mm.InterruptProcessingException()
    except Exception:
        node_data = get_chooser_cache()
        if id in node_data:
            cleanup_session_data(id)
        return {"result": (blank_image(), blank_audio(), "")}


# WS endpoint
@PromptServer.instance.routes.post("/adv/image_chooser_message")
async def handle_adv_image_selection(request):
    try:
        data = await request.json()
        node_id = data.get("node_id")
        selected = data.get("selected", [])
        action = data.get("action")
        edited_texts = data.get("texts")
        print(f"[ADVPickAnyChooser] selection request node_id={node_id} action={action} selected_type={type(selected).__name__}")

        resolved_id = resolve_cached_node_id(node_id)
        if resolved_id is None:
            print(f"[ADVPickAnyChooser] no matching session for node_id={node_id}")
            return web.json_response({"code": -1, "error": "Node data does not exist"})
        print(f"[ADVPickAnyChooser] resolved node_id={node_id} -> {resolved_id}")

        node_data = get_chooser_cache()
        node_info = node_data[resolved_id]
        if "total_count" not in node_info:
            return web.json_response({"code": -1, "error": "The node has been processed"})

        if action == "cancel":
            node_info["cancelled"] = True
            node_info["selected"] = []
        elif action == "select" and isinstance(selected, list):
            valid_indices = [idx for idx in selected if isinstance(idx, int) and 0 <= idx < node_info["total_count"]]
            if valid_indices:
                node_info["selected"] = valid_indices
                node_info["cancelled"] = False
                if isinstance(edited_texts, list):
                    node_info["edited_texts"] = [str(item) for item in edited_texts]
            else:
                return web.json_response({"code": -1, "error": "Invalid Selection Index"})
        elif action == "select" and isinstance(selected, dict):
            if node_info.get("media_type") != "mixed":
                return web.json_response({"code": -1, "error": "Invalid selection payload for media type"})
            picked = {}
            images_count = node_info.get("images", [])
            audios_count = node_info.get("audios", [])
            texts_count = node_info.get("texts", [])
            limits = {"image": len(images_count), "audio": len(audios_count), "text": len(texts_count)}
            for key in ("image", "audio", "text"):
                value = selected.get(key, None)
                if value is None:
                    continue
                if isinstance(value, str) and value.isdigit():
                    value = int(value)
                if isinstance(value, int) and 0 <= value < limits[key]:
                    picked[key] = value
                else:
                    return web.json_response({"code": -1, "error": f"Invalid {key} selection index"})
            node_info["selected"] = picked
            node_info["cancelled"] = False
            if isinstance(edited_texts, list):
                node_info["edited_texts"] = [str(item) for item in edited_texts]
        else:
            return web.json_response({"code": -1, "error": "Invalid operation"})

        node_info["event"].set()
        return web.json_response({"code": 1})

    except Exception:
        return web.json_response({"code": -1, "message": "Request Failed"})


@PromptServer.instance.routes.get("/adv/chooser_audio")
async def handle_adv_audio_preview(request):
    node_id = request.query.get("node_id")
    token = request.query.get("token")
    try:
        index = int(request.query.get("index", "0"))
    except Exception:
        index = 0

    node_info = get_chooser_cache().get(node_id)
    if not node_info or node_info.get("audio_token") != token:
        return web.Response(status=404)
    audio_files = node_info.get("audio_files") or []
    if index < 0 or index >= len(audio_files):
        return web.Response(status=404)
    return web.Response(body=audio_files[index], content_type="audio/wav")


class ADVPickAnyChooser(PreviewImage):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["Always Pause", "Keep Last Selection"], {"default": "Always Pause"}),
                "preview_rescale": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "images": ("IMAGE",),
                "audios": ("AUDIO",),
                "texts": ("STRING", {"forceInput": True}),
                "auto_pick": ("BOOLEAN", {"default": False}),
            },
            "hidden": {"prompt": "PROMPT", "my_unique_id": "UNIQUE_ID", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("image", "audio", "text")
    FUNCTION = "chooser"
    OUTPUT_NODE = True
    INPUT_IS_LIST = True
    CATEGORY = "story/utility"

    last_ic = {}

    @classmethod
    def IS_CHANGED(cls, my_unique_id, **kwargs):
        return cls.last_ic.get(my_unique_id[0], True)

    def chooser(self, prompt=None, my_unique_id=None, extra_pnginfo=None, **kwargs):
        uid = str(my_unique_id[0])

        for x in kwargs:
            if x not in {"images", "audios", "texts"}:
                kwargs[x] = kwargs[x][0]

        images_arg = kwargs.pop("images", None)
        audios_arg = kwargs.pop("audios", None)
        texts_arg = kwargs.pop("texts", None)
        auto_pick = kwargs.pop("auto_pick", False)
        mode = kwargs.pop("mode", "Always Pause")
        preview_rescale = kwargs.pop("preview_rescale", 1.0)

        # Defaults when a media type is not connected
        selected_image = blank_image()
        selected_audio = blank_audio()
        selected_text = ""

        images_in = normalize_images(images_arg)
        audios = split_audio_batches(audios_arg)
        texts = normalize_texts(texts_arg)

        if auto_pick:
            if images_in:
                selected_image = random.choice(images_in)
            if audios:
                selected_audio = random.choice(audios)
            if texts:
                selected_text = random.choice(texts)
            return (selected_image, selected_audio, selected_text)

        has_images = len(images_in) > 0
        has_audios = len(audios) > 0
        has_texts = len(texts) > 0
        connected_types = int(has_images) + int(has_audios) + int(has_texts)

        if connected_types > 1:
            preview_urls = []
            if has_images:
                images_preview = []
                for image in images_in:
                    if preview_rescale < 1.0:
                        b, h, w, c = image.shape
                        nh, nw = max(1, int(h * preview_rescale)), max(1, int(w * preview_rescale))
                        scaled = (
                            F.interpolate(image.permute(0, 3, 1, 2), size=(nh, nw), mode="bilinear")
                            .permute(0, 2, 3, 1)
                        )
                        images_preview.append(scaled)
                    else:
                        images_preview.append(image)
                try:
                    pnginfo = extra_pnginfo[0]
                except Exception:
                    pnginfo = None
                preview_urls = save_image_list(self, images_preview, prompt, pnginfo)

            audio_payload = []
            if has_audios:
                token, audio_files, audio_payload = prepare_audio_payload(uid, audios)
                node_data = get_chooser_cache()
                node_data[uid] = {"audio_token": token, "audio_files": audio_files}

            try:
                PromptServer.instance.send_sync(
                    "adv-image-choose",
                    {"id": uid, "type": "mixed", "urls": preview_urls, "audios": audio_payload, "texts": texts},
                )
            except Exception:
                pass

            mixed_items = {
                "images": images_in if has_images else [],
                "audios": audios if has_audios else [],
                "texts": texts if has_texts else [],
            }
            return wait_for_chooser(uid, mixed_items, mode, "mixed")

        if has_images:
            images_preview = []
            for image in images_in:
                if preview_rescale < 1.0:
                    b, h, w, c = image.shape
                    nh, nw = max(1, int(h * preview_rescale)), max(1, int(w * preview_rescale))
                    scaled = (
                        F.interpolate(image.permute(0, 3, 1, 2), size=(nh, nw), mode="bilinear")
                        .permute(0, 2, 3, 1)
                    )
                    images_preview.append(scaled)
                else:
                    images_preview.append(image)

            try:
                pnginfo = extra_pnginfo[0]
            except Exception:
                pnginfo = None

            urls = save_image_list(self, images_preview, prompt, pnginfo)

            try:
                PromptServer.instance.send_sync("adv-image-choose", {"id": uid, "type": "image", "urls": urls})
            except Exception:
                pass
            image_result_payload = wait_for_chooser(uid, images_in, mode, "image")
            selected_image = image_result_payload["result"][0]

        if audios:
            token, audio_files, payload = prepare_audio_payload(uid, audios)
            node_data = get_chooser_cache()
            node_data[uid] = {"audio_token": token, "audio_files": audio_files}
            try:
                PromptServer.instance.send_sync("adv-image-choose", {"id": uid, "type": "audio", "audios": payload})
            except Exception:
                pass
            audio_result_payload = wait_for_chooser(uid, audios, mode, "audio")
            selected_audio = audio_result_payload["result"][1]

        if texts:
            try:
                PromptServer.instance.send_sync("adv-image-choose", {"id": uid, "type": "text", "texts": texts})
            except Exception:
                pass
            text_result_payload = wait_for_chooser(uid, texts, mode, "text")
            selected_text = text_result_payload["result"][2]

        return (selected_image, selected_audio, selected_text)


class ADVAudioSeries:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {f"audio_{i}": ("AUDIO",) for i in range(1, 9)}
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audios",)
    FUNCTION = "series"
    OUTPUT_IS_LIST = (True,)
    CATEGORY = "story/utility"

    def series(self, **kwargs):
        return (split_audio_batches([kwargs.get(f"audio_{i}") for i in range(1, 9)]),)


class ADVTextSeries:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                f"text_{i}": ("STRING", {"multiline": True, "default": ""}) for i in range(1, 9)
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("texts",)
    FUNCTION = "series"
    OUTPUT_IS_LIST = (True,)
    CATEGORY = "story/utility"

    def series(self, **kwargs):
        texts = [kwargs.get(f"text_{i}", "") for i in range(1, 9)]
        return ([text for text in texts if str(text) != ""],)


class ADVAudioSeries4:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {f"audio_{i}": ("AUDIO",) for i in range(1, 5)}
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audios",)
    FUNCTION = "series"
    OUTPUT_IS_LIST = (True,)
    CATEGORY = "story/utility"

    def series(self, **kwargs):
        return (split_audio_batches([kwargs.get(f"audio_{i}") for i in range(1, 5)]),)


class ADVTextSeries4:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {
                f"text_{i}": ("STRING", {"multiline": True, "default": ""}) for i in range(1, 5)
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("texts",)
    FUNCTION = "series"
    OUTPUT_IS_LIST = (True,)
    CATEGORY = "story/utility"

    def series(self, **kwargs):
        texts = [kwargs.get(f"text_{i}", "") for i in range(1, 5)]
        return ([text for text in texts if str(text) != ""],)


class ADVImageSeries4:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "optional": {f"image_{i}": ("IMAGE",) for i in range(1, 5)}
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "series"
    OUTPUT_IS_LIST = (True,)
    CATEGORY = "story/utility"

    def series(self, **kwargs):
        return (normalize_images([kwargs.get(f"image_{i}") for i in range(1, 5)]),)


NODE_CLASS_MAPPINGS = {
    "ADVPickAnyChooser": ADVPickAnyChooser,
    "ADVAudioSeries": ADVAudioSeries,
    "ADVTextSeries": ADVTextSeries,
    "ADVAudioSeries4": ADVAudioSeries4,
    "ADVTextSeries4": ADVTextSeries4,
    "ADVImageSeries4": ADVImageSeries4,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ADVPickAnyChooser": "ADV Pick Any Chooser",
    "ADVAudioSeries": "ADV Audio Series",
    "ADVTextSeries": "ADV Text Series",
    "ADVAudioSeries4": "ADV Audio Series (4)",
    "ADVTextSeries4": "ADV Text Series (4)",
    "ADVImageSeries4": "ADV Image Series (4)",
}
WEB_DIRECTORY = "web/js"
