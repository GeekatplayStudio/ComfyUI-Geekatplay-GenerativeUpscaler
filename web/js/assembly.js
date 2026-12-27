// Geekatplay Studio - Vladimir Chopine - geekatplay.com
// Live tile assembly view: the tile grid with its overlaps, and each tile from its first sampling steps to finished.
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const TILED_NODES = new Set(["GGUGenerativeUpscale", "GGURestoreTiles", "GGUGenerativeTileRefine", "GGUVerifyRepair"]);

function picture(b64) {
    const img = new Image();
    img.src = "data:image/jpeg;base64," + b64;
    return img.decode().then(() => img);
}

class AssemblyView {
    constructor() {
        this.element = document.createElement("div");
        this.element.style.cssText = "width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:#111;border-radius:6px;overflow:hidden;color:#888;font:12px sans-serif;";
        this.element.textContent = "The tiles are assembled here while the node runs.";
        this.canvas = document.createElement("canvas");
        this.canvas.style.cssText = "max-width:100%;max-height:100%;object-fit:contain;";
        this.work = document.createElement("canvas");
        this.overlaps = document.createElement("canvas");  // every overlap zone once, so zones where several tiles meet are not darker
        this.queue = Promise.resolve();
    }

    receive(message) {
        // pictures decode asynchronously; keep the messages in order
        this.queue = this.queue.then(() => this.handle(message)).catch((error) => console.error("[GenerativeUpscaler] assembly view", error));
    }

    async handle(m) {
        const img = m.image ? await picture(m.image) : null;
        if (m.kind === "stage") {
            const s = m.scale;
            this.title = m.title;
            this.boxes = m.boxes.map(([x0, y0, x1, y1]) => [x0 * s, y0 * s, (x1 - x0) * s, (y1 - y0) * s]);
            for (const c of [this.canvas, this.work, this.overlaps]) {
                c.width = Math.round(m.width * s);
                c.height = Math.round(m.height * s);
            }
            const zones = this.overlaps.getContext("2d");
            zones.fillStyle = "rgb(255, 170, 0)";
            for (let i = 0; i < this.boxes.length; i++) {
                for (let j = i + 1; j < this.boxes.length; j++) {
                    const [ax, ay, aw, ah] = this.boxes[i], [bx, by, bw, bh] = this.boxes[j];
                    const x = Math.max(ax, bx), y = Math.max(ay, by), w = Math.min(ax + aw, bx + bw) - x, h = Math.min(ay + ah, by + bh) - y;
                    if (w > 0 && h > 0) zones.fillRect(x, y, w, h);
                }
            }
            const ctx = this.work.getContext("2d");
            ctx.fillStyle = "#16181c";
            ctx.fillRect(0, 0, this.work.width, this.work.height);
            if (img) {
                ctx.globalAlpha = 0.3;
                ctx.drawImage(img, 0, 0, this.work.width, this.work.height);
                ctx.globalAlpha = 1;
            }
            this.done = new Set();
            this.current = -1;
            this.live = null;
            this.step = "";
            if (!this.canvas.isConnected) this.element.replaceChildren(this.canvas);
        } else if (!this.boxes) {
            return;
        } else if (m.kind === "tile") {
            this.current = m.index;
            this.live = img;
            this.step = "";
        } else if (m.kind === "step") {
            this.current = m.index;
            this.live = img;
            this.step = ` · step ${m.step}/${m.total}`;
        } else if (m.kind === "done") {
            this.work.getContext("2d").drawImage(img, ...this.boxes[m.index]);
            this.done.add(m.index);
            this.live = null;
            this.step = "";
        }
        this.draw();
    }

    draw() {
        const ctx = this.canvas.getContext("2d");
        const line = Math.max(1, this.canvas.width / 600);
        ctx.drawImage(this.work, 0, 0);
        if (this.live && this.current >= 0) ctx.drawImage(this.live, ...this.boxes[this.current]);
        ctx.globalAlpha = 0.14;
        ctx.drawImage(this.overlaps, 0, 0);
        ctx.globalAlpha = 1;
        ctx.lineWidth = line;
        this.boxes.forEach((box, i) => {
            ctx.strokeStyle = this.done.has(i) ? "rgba(120, 220, 140, 0.55)" : "rgba(255, 255, 255, 0.3)";
            ctx.strokeRect(...box);
        });
        if (this.current >= 0) {
            ctx.lineWidth = line * 3;
            ctx.strokeStyle = "#3ad0ff";
            ctx.strokeRect(...this.boxes[this.current]);
        }
        const tile = this.current >= 0 ? ` · tile ${this.current + 1}/${this.boxes.length}` : "";
        const text = this.done.size === this.boxes.length ? `${this.title} · ${this.boxes.length} tiles done` : `${this.title}${tile}${this.step}`;
        ctx.font = `${Math.round(line * 14)}px sans-serif`;
        const pad = line * 6;
        ctx.fillStyle = "rgba(0, 0, 0, 0.6)";
        ctx.fillRect(0, 0, ctx.measureText(text).width + pad * 2, line * 14 + pad * 2);
        ctx.fillStyle = "#fff";
        ctx.textBaseline = "top";
        ctx.fillText(text, pad, pad);
    }
}

app.registerExtension({
    name: "Geekatplay.GenerativeUpscaler.Assembly",
    setup() {
        api.addEventListener("ggu.assembly", ({ detail }) => app.graph.getNodeById(detail.node)?.gguAssembly?.receive(detail));
    },
    nodeCreated(node) {
        if (!TILED_NODES.has(node.comfyClass)) return;
        node.gguAssembly = new AssemblyView();
        const widget = node.addDOMWidget("assembly", "ggu_assembly", node.gguAssembly.element, {
            serialize: false,
            getValue() { return ""; },
            setValue() {},
            getMinHeight: () => 240,
        });
        // the frontend only skips a widget whose own `serialize` is false; an extra saved value makes it drop all of them
        widget.serialize = false;
    },
});
