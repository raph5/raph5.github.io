// <track-menu> wraps a <wasm-runtime> and shows a play/stop button for each
// .midi file bound to it. The `args` attribute is the argument template passed
// to the runtime, where `{track}` is replaced by the path of the track.
//
// <track-menu args="-dls gm.dls -midi {track}">
//   <wasm-runtime src="/assets/synth.wasm">
//     <wasm-file path="gm.dls" src="/assets/gm.dls"></wasm-file>
//     <wasm-file path="song.midi" src="/assets/song.midi"></wasm-file>
//   </wasm-runtime>
// </track-menu>

const STYLE = `
:host { display: block; container-type: inline-size }
ul { display: grid; grid-template-columns: 1fr; column-gap: 16px; margin: 0 0 16px; padding: 0; list-style: none }
@container (min-width: 480px) {
  ul { grid-template-columns: repeat(3, 1fr) }
}
li { display: flex; align-items: center; gap: 12px; padding: 4px 0; font-size: 14px; font-family: 'Noto Sans Mono', monospace }
li.playing .name { font-weight: bold }
button { width: 64px; padding: 2px 0; font: inherit; color: var(--fg1, #000); background: var(--bg1, #fff); border: 1px solid var(--fg1, #000); cursor: pointer }
button:hover, li.playing button { color: var(--bg1, #fff); background: var(--fg1, #000) }
`;

class TrackMenuComponent extends HTMLElement {
  #runtime = null;
  #items = new Map(); // track path -> <li>
  #playing = null;

  connectedCallback() {
    if (this.shadowRoot) return;
    this.#runtime = this.querySelector(":scope > wasm-runtime");
    if (this.#runtime == null) return;
    this.#runtime.setAttribute("stopped", "");

    const tracks = [...this.#runtime.querySelectorAll(":scope > wasm-file")]
      .map(el => el.getAttribute("path"))
      .filter(path => /\.midi?$/i.test(path));

    const list = document.createElement("ul");
    for (const track of tracks) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      const name = document.createElement("span");
      button.type = "button";
      button.textContent = "play";
      button.setAttribute("aria-label", `play ${track}`);
      button.addEventListener("click", () => this.toggle(track));
      name.className = "name";
      name.textContent = track.replace(/\.midi?$/i, "");
      item.append(button, name);
      list.appendChild(item);
      this.#items.set(track, item);
    }

    const style = document.createElement("style");
    style.textContent = STYLE;
    const shadow = this.attachShadow({ mode: "open" });
    shadow.append(style, list, document.createElement("slot"));
  }

  toggle(track) {
    if (this.#playing == track) this.stop();
    else this.play(track);
  }

  play(track) {
    const template = this.getAttribute("args") ?? "{track}";
    this.#runtime.setAttribute("args", template.replaceAll("{track}", track));
    this.#runtime.removeAttribute("stopped");
    this.#setPlaying(track);
  }

  stop() {
    this.#runtime.setAttribute("stopped", "");
    this.#setPlaying(null);
  }

  #setPlaying(track) {
    for (const [path, item] of this.#items) {
      const playing = path == track;
      const button = item.querySelector("button");
      item.classList.toggle("playing", playing);
      button.textContent = playing ? "stop" : "play";
      button.setAttribute("aria-label", `${playing ? "stop" : "play"} ${path}`);
    }
    this.#playing = track;
  }
}

customElements.define("track-menu", TrackMenuComponent);
