import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ComfyDialog, $el } from "../../scripts/ui.js";

const CHOOSER_CLASSES = new Set(["ADVPickAnyChooser"]);
const EVENT_IMAGE_CHOOSE = "adv-image-choose";
const EVENT_PICK_ANY_CHOOSE = "adv-pick-any-choose";
const EVENT_KEEP = "adv-image-keep-selection";
const MESSAGE_URL = "/adv/image_chooser_message";

function previewFormatParam() {
    try {
        return app.getPreviewFormatParam ? app.getPreviewFormatParam() : "";
    } catch {
        return "";
    }
}

function buildImageUrl(image) {
    const filename = encodeURIComponent(image?.filename ?? "");
    const type = encodeURIComponent(image?.type ?? "temp");
    const subfolder = encodeURIComponent(image?.subfolder ?? "");
    return `/view?filename=${filename}&type=${type}&subfolder=${subfolder}${previewFormatParam()}`;
}

async function postSelection(nodeId, action, selected = [], texts = null) {
    const response = await api.fetchApi(MESSAGE_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            node_id: String(nodeId),
            selected,
            action,
            texts,
        }),
    });
    try {
        const json = await response.json();
        if (!json || json.code !== 1) {
            console.warn("[ADVPickAnyChooser] Selection rejected", { nodeId, action, selected, json });
        }
    } catch {
        console.warn("[ADVPickAnyChooser] Invalid selection response", { nodeId, action, selected });
    }
}

function showImagesOnNode(node, urls) {
    node.imgs = [];
    for (const urlInfo of urls || []) {
        const img = new Image();
        img.onload = () => app.graph.setDirtyCanvas(true, true);
        img.src = buildImageUrl(urlInfo);
        node.imgs.push(img);
    }
    node.setSizeForImage?.();
    node.setDirtyCanvas?.(true, true);
}

class ADVChooserDialog extends ComfyDialog {
    constructor() {
        super();
        this.node = null;
        this.requestId = null;
        this.selected = new Set();
        this.sent = false;
        this.mediaType = "image";
        this.textEditors = [];
        this.choiceElements = [];
        this.selectedByType = { image: null, audio: null, text: null };
        this.selectedElementByType = { image: null, audio: null, text: null };
        this.availableTypes = [];
    }

    toggle(index, element, type = "image") {
        if (this.mediaType === "mixed" || this.mediaType !== "image") {
            const previous = this.selectedElementByType[type];
            if (previous) {
                previous.style.border = "3px solid transparent";
            }
            this.selectedByType[type] = index;
            this.selectedElementByType[type] = element;
            element.style.border = "3px solid #4ade80";
            return;
        }

        if (this.selected.has(index)) {
            this.selected.delete(index);
            element.style.border = "3px solid transparent";
        } else {
            this.selected.add(index);
            element.style.border = "3px solid #4ade80";
        }
    }

    makeImageItems(urls) {
        return (urls || []).map((urlInfo, index) => {
            const img = $el("img", {
                src: buildImageUrl(urlInfo),
                style: {
                    width: "100%",
                    display: "block",
                    cursor: "pointer",
                    borderRadius: "8px",
                    border: "3px solid transparent",
                    boxSizing: "border-box",
                    background: "#111827",
                },
                dataset: { vpChoice: "1" },
                onclick: () => this.toggle(index, img, "image"),
            });

            return $el("div", {
                style: {
                    background: "#0f172a",
                    padding: "8px",
                    borderRadius: "10px",
                },
            }, [img]);
        });
    }

    makeAudioItems(audios) {
        return (audios || []).map((audioInfo, index) => {
            const card = $el("div", {
                style: {
                    background: "#0f172a",
                    padding: "12px",
                    borderRadius: "10px",
                    border: "3px solid transparent",
                    boxSizing: "border-box",
                    cursor: "pointer",
                },
                dataset: { vpChoice: "1" },
                onclick: (event) => {
                    if (event.target?.tagName?.toLowerCase() === "audio") {
                        return;
                    }
                    this.toggle(index, card, "audio");
                },
            }, [
                $el("div", {
                    textContent: `Audio ${index + 1}`,
                    style: {
                        marginBottom: "8px",
                        fontSize: "13px",
                        color: "#d1d5db",
                    },
                }),
                $el("audio", {
                    controls: true,
                    src: audioInfo.url,
                    style: {
                        width: "100%",
                    },
                }),
            ]);
            return card;
        });
    }

    makeTextItems(texts) {
        this.textEditors = [];
        return (texts || []).map((text, index) => {
            const editor = $el("textarea", {
                value: String(text ?? ""),
                style: {
                    width: "100%",
                    minHeight: "160px",
                    resize: "vertical",
                    color: "#e5e7eb",
                    background: "#111827",
                    border: "1px solid #334155",
                    borderRadius: "6px",
                    padding: "10px",
                    boxSizing: "border-box",
                    fontFamily: "monospace",
                    fontSize: "13px",
                },
                onclick: (event) => event.stopPropagation(),
            });
            this.textEditors[index] = editor;

            const card = $el("div", {
                style: {
                    background: "#0f172a",
                    padding: "10px",
                    borderRadius: "10px",
                    border: "3px solid transparent",
                    boxSizing: "border-box",
                    cursor: "pointer",
                },
                dataset: { vpChoice: "1" },
                onclick: () => this.toggle(index, card, "text"),
            }, [
                $el("div", {
                    textContent: `Text ${index + 1}`,
                    style: {
                        marginBottom: "8px",
                        fontSize: "13px",
                        color: "#d1d5db",
                    },
                }),
                editor,
            ]);
            return card;
        });
    }

    showChooser(node, payload) {
        this.node = node;
        this.requestId = String(payload.id ?? node?.id ?? "");
        this.selected = new Set();
        this.sent = false;
        this.mediaType = payload.type || "image";
        this.textEditors = [];
        this.choiceElements = [];
        this.selectedByType = { image: null, audio: null, text: null };
        this.selectedElementByType = { image: null, audio: null, text: null };
        this.availableTypes = [];

        let title = "Choose images to continue";
        let items = this.makeImageItems(payload.urls);
        if (this.mediaType === "mixed") {
            title = "Choose one item per connected type";
            const sections = [];
            if ((payload.urls || []).length > 0) {
                this.availableTypes.push("image");
                sections.push($el("h4", { textContent: "Images", style: { margin: "0 0 8px 0" } }));
                sections.push($el("div", {
                    style: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "12px", marginBottom: "16px" },
                }, this.makeImageItems(payload.urls)));
            }
            if ((payload.audios || []).length > 0) {
                this.availableTypes.push("audio");
                sections.push($el("h4", { textContent: "Audios", style: { margin: "0 0 8px 0" } }));
                sections.push($el("div", {
                    style: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "12px", marginBottom: "16px" },
                }, this.makeAudioItems(payload.audios)));
            }
            if ((payload.texts || []).length > 0) {
                this.availableTypes.push("text");
                sections.push($el("h4", { textContent: "Texts", style: { margin: "0 0 8px 0" } }));
                sections.push($el("div", {
                    style: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "12px" },
                }, this.makeTextItems(payload.texts)));
            }
            items = sections;
        } else if (this.mediaType === "audio") {
            title = "Choose audio to continue";
            this.availableTypes = ["audio"];
            items = this.makeAudioItems(payload.audios);
        } else if (this.mediaType === "text") {
            title = "Choose text to continue";
            this.availableTypes = ["text"];
            items = this.makeTextItems(payload.texts);
        } else {
            this.availableTypes = ["image"];
        }
        this.choiceElements = items;

        const content = $el("div", {
            style: {
                minWidth: "min(1000px, 90vw)",
                maxWidth: "90vw",
            },
        }, [
            $el("h3", {
                textContent: title,
                style: {
                    margin: "0 0 12px 0",
                },
            }),
            this.mediaType === "mixed"
                ? $el("div", {}, items)
                : $el("div", {
                    style: {
                        display: "grid",
                        gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
                        gap: "12px",
                    },
                }, items),
        ]);

        super.show(content);
    }

    createButtons() {
        return [
            $el("button", {
                type: "button",
                textContent: "Continue",
                onclick: async () => {
                    if (!this.node) {
                        return;
                    }
                    if (this.mediaType === "image" && this.selected.size === 0) {
                        return;
                    } else if ((this.mediaType === "audio" || this.mediaType === "text") && this.selectedByType[this.mediaType] === null) {
                        return;
                    }
                    this.sent = true;
                    const texts = (this.mediaType === "text" || this.mediaType === "mixed") ? this.textEditors.map((item) => item?.value ?? "") : null;
                    const selectedPayload = this.mediaType === "mixed"
                        ? Object.fromEntries(Object.entries(this.selectedByType).filter(([, value]) => value !== null && value !== undefined))
                        : (this.mediaType === "image" ? [...this.selected] : [this.selectedByType[this.mediaType]]);
                    await postSelection(this.requestId ?? this.node.id, "select", selectedPayload, texts);
                    super.close();
                },
            }),
            $el("button", {
                type: "button",
                textContent: "Cancel",
                onclick: async () => {
                    if (this.node) {
                        this.sent = true;
                        await postSelection(this.requestId ?? this.node.id, "cancel");
                    }
                    super.close();
                },
            }),
        ];
    }

    close() {
        if (!this.sent && this.node) {
            postSelection(this.requestId ?? this.node.id, "cancel").catch(() => {});
        }
        super.close();
    }
}

const chooserDialog = new ADVChooserDialog();

function resolveNodeByEventId(eventId) {
    const direct = app.graph?._nodes_by_id?.[eventId];
    if (direct) {
        return direct;
    }
    const asText = String(eventId ?? "");
    const candidates = [
        asText,
        asText.includes(":") ? asText.split(":").pop() : null,
        asText.includes(".") ? asText.split(".").pop() : null,
    ].filter(Boolean);
    for (const candidate of candidates) {
        const node = app.graph?._nodes_by_id?.[candidate] ?? app.graph?._nodes_by_id?.[Number(candidate)];
        if (node) {
            return node;
        }
    }
    return null;
}

function displayPreviewImages(event) {
    const node = resolveNodeByEventId(event.detail.id);
    if (!node) {
        console.warn(`[ADVPickAnyChooser] Missing node ${event.detail.id}`);
        return;
    }

    const payload = event.detail || {};
    if (!payload.type && Array.isArray(payload.audios)) {
        payload.type = "audio";
    } else if (!payload.type && Array.isArray(payload.texts)) {
        payload.type = "text";
    }

    if ((payload.type || "image") === "image") {
        showImagesOnNode(node, payload.urls || []);
    }
    chooserDialog.showChooser(node, payload);
}

function applyKeptSelection(event) {
    const node = app.graph._nodes_by_id[event.detail.id];
    if (!node) {
        return;
    }
    node.setDirtyCanvas?.(true, true);
}

if (!globalThis.__advPickAnyChooserRegistered) {
    globalThis.__advPickAnyChooserRegistered = true;
    app.registerExtension({
        name: "story.advPickAnyChooser",
        setup() {
            api.addEventListener(EVENT_IMAGE_CHOOSE, displayPreviewImages);
            api.addEventListener(EVENT_PICK_ANY_CHOOSE, displayPreviewImages);
            api.addEventListener(EVENT_KEEP, applyKeptSelection);
        },

        async nodeCreated(node) {
            if (!CHOOSER_CLASSES.has(node.comfyClass)) {
                return;
            }

            node.setProperty("values", []);
        },
    });
}
