import { WasmRuntime, WasmFile } from "../deps/wasm-run-lib";

class WasmRuntimeComponent extends HTMLElement {
  #controller = null;
  #runtime = null;

  constructor() {
    super();
  }

  async connectedCallback() {
    const runtime = new WasmRuntime();
    const controller = new AbortController();
    this.#controller = controller;

    // async initialization
    await runtime.init(fetch(this.getAttribute("src"), { signal: controller.signal }));
    controller.signal.throwIfAborted();
    this.#runtime = runtime;

    const shadow = this.attachShadow({ mode: "open" });
    const canvas = document.createElement("canvas");
    const style = document.createElement("style");
    canvas.setAttribute("tabindex", "0");
    style.textContent = ":host { display: block } canvas { display: block; width: 100% }";
    shadow.appendChild(canvas);
    shadow.appendChild(style);

    const args = (this.getAttribute("args") ?? "").split(" ").filter(a => a != "");
    runtime.mount(canvas);
    runtime.start(args);
  }

  disconnectedCallback() {
    this.#controller.abort();
    if (this.#runtime != null) {
      this.#runtime.stop();
      this.#runtime.unmount();
      this.#runtime = null;
    }
  }
}

customElements.define("wasm-runtime", WasmRuntimeComponent);
