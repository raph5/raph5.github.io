import { WasmRuntime, WasmFile } from "../deps/wasm-run-lib";

async function wasmFileLoad(el, signal) {
  if (!el.hasAttribute("src")) {
    return new WasmFile(new TextEncoder().encode(el.textContent));
  }
  const res = await fetch(el.getAttribute("src"), { signal: signal });
  if (!res.ok) throw new Error(`wasm-file: ${res.status} for ${res.url}`);
  return new WasmFile(await res.arrayBuffer());
}

class WasmRuntimeComponent extends HTMLElement {
  static observedAttributes = ["args", "stopped"];

  #controller = null;
  runtime = null;

  constructor() {
    super();
  }

  async connectedCallback() {
    const runtime = new WasmRuntime();
    const controller = new AbortController();
    this.#controller = controller;

    // async initialization
    const file_elements = [...this.querySelectorAll(":scope > wasm-file")];
    const [, files] = await Promise.all([
      runtime.init(fetch(this.getAttribute("src"), { signal: controller.signal })),
      Promise.all(file_elements.map(el => wasmFileLoad(el, controller.signal))),
    ]);
    controller.signal.throwIfAborted();
    for (const i in file_elements) {
      runtime.bind_file(file_elements[i].getAttribute("path"), files[i]);
    }
    this.runtime = runtime;

    const shadow = this.attachShadow({ mode: "open" });
    const canvas = document.createElement("canvas");
    const style = document.createElement("style");
    canvas.setAttribute("tabindex", "0");
    style.textContent = ":host { display: block } canvas { display: block; width: 100% }";
    shadow.appendChild(canvas);
    shadow.appendChild(style);

    runtime.mount(canvas);
    this.#restart();
  }

  #restart() {
    if (this.runtime == null) return;
    this.runtime.stop();
    if (!this.hasAttribute("stopped")) {
      const args = (this.getAttribute("args") ?? "").split(" ").filter(a => a != "");
      this.runtime.start(["a.wasm", ...args]);
    }
  }

  disconnectedCallback() {
    this.#controller.abort();
    if (this.runtime != null) {
      this.runtime.stop();
      this.runtime.unmount();
      this.runtime = null;
    }
  }

  attributeChangedCallback(name, oldValue, newValue) {
    if (oldValue !== newValue) this.#restart();
  }
}

customElements.define("wasm-runtime", WasmRuntimeComponent);
