
// Keyboard keys enum
export const KEY = {
  APOSTROPHE: 0,       // Key: '
  COMMA: 1,            // Key: ,
  MINUS: 2,            // Key: -
  PERIOD: 3,           // Key: .
  SLASH: 4,            // Key: /
  ZERO: 5,             // Key: 0
  ONE: 6,              // Key: 1
  TWO: 7,              // Key: 2
  THREE: 8,            // Key: 3
  FOUR: 9,             // Key: 4
  FIVE: 10,            // Key: 5
  SIX: 11,             // Key: 6
  SEVEN: 12,           // Key: 7
  EIGHT: 13,           // Key: 8
  NINE: 14,            // Key: 9
  SEMICOLON: 15,       // Key: ;
  EQUAL: 16,           // Key: =
  A: 17,               // Key: A | a
  B: 18,               // Key: B | b
  C: 19,               // Key: C | c
  D: 20,               // Key: D | d
  E: 21,               // Key: E | e
  F: 22,               // Key: F | f
  G: 23,               // Key: G | g
  H: 24,               // Key: H | h
  I: 25,               // Key: I | i
  J: 26,               // Key: J | j
  K: 27,               // Key: K | k
  L: 28,               // Key: L | l
  M: 29,               // Key: M | m
  N: 30,               // Key: N | n
  O: 31,               // Key: O | o
  P: 32,               // Key: P | p
  Q: 33,               // Key: Q | q
  R: 34,               // Key: R | r
  S: 35,               // Key: S | s
  T: 36,               // Key: T | t
  U: 37,               // Key: U | u
  V: 38,               // Key: V | v
  W: 39,               // Key: W | w
  X: 40,               // Key: X | x
  Y: 41,               // Key: Y | y
  Z: 42,               // Key: Z | z
  LEFT_BRACKET: 43,    // Key: [
  BACKSLASH: 44,       // Key: '\'
  RIGHT_BRACKET: 45,   // Key: ]
  GRAVE: 46,           // Key: `
  SPACE: 47,           // Key: Space
  ESCAPE: 48,          // Key: Esc
  ENTER: 49,           // Key: Enter
  TAB: 50,             // Key: Tab
  BACKSPACE: 51,       // Key: Backspace
  INSERT: 52,          // Key: Ins
  DELETE: 53,          // Key: Del
  RIGHT: 54,           // Key: Cursor right
  LEFT: 55,            // Key: Cursor left
  DOWN: 56,            // Key: Cursor down
  UP: 57,              // Key: Cursor up
  PAGE_UP: 58,         // Key: Page up
  PAGE_DOWN: 59,       // Key: Page down
  HOME: 60,            // Key: Home
  END: 61,             // Key: End
  CAPS_LOCK: 62,       // Key: Caps lock
  SCROLL_LOCK: 63,     // Key: Scroll down
  NUM_LOCK: 64,        // Key: Num lock
  PRINT_SCREEN: 65,    // Key: Print screen
  PAUSE: 66,           // Key: Pause
  F1: 67,              // Key: F1
  F2: 68,              // Key: F2
  F3: 69,              // Key: F3
  F4: 70,              // Key: F4
  F5: 71,              // Key: F5
  F6: 72,              // Key: F6
  F7: 73,              // Key: F7
  F8: 74,              // Key: F8
  F9: 75,              // Key: F9
  F10: 76,             // Key: F10
  F11: 77,             // Key: F11
  F12: 78,             // Key: F12
  LEFT_SHIFT: 79,      // Key: Shift left
  LEFT_CONTROL: 80,    // Key: Control left
  LEFT_ALT: 81,        // Key: Alt left
  LEFT_SUPER: 82,      // Key: Super left
  RIGHT_SHIFT: 83,     // Key: Shift right
  RIGHT_CONTROL: 84,   // Key: Control right
  RIGHT_ALT: 85,       // Key: Alt right
  RIGHT_SUPER: 86,     // Key: Super right
  KB_MENU: 87,         // Key: KB menu
  KP_0: 88,            // Key: Keypad 0
  KP_1: 89,            // Key: Keypad 1
  KP_2: 90,            // Key: Keypad 2
  KP_3: 91,            // Key: Keypad 3
  KP_4: 92,            // Key: Keypad 4
  KP_5: 93,            // Key: Keypad 5
  KP_6: 94,            // Key: Keypad 6
  KP_7: 95,            // Key: Keypad 7
  KP_8: 96,            // Key: Keypad 8
  KP_9: 97,            // Key: Keypad 9
  KP_DECIMAL: 98,      // Key: Keypad .
  KP_DIVIDE: 99,       // Key: Keypad /
  KP_MULTIPLY: 100,    // Key: Keypad *
  KP_SUBTRACT: 101,    // Key: Keypad -
  KP_ADD: 102,         // Key: Keypad +
  KP_ENTER: 103,       // Key: Keypad Enter
  KP_EQUAL: 104,       // Key: Keypad =
};

// Mouse button enum
export const BUTTON = {
  LEFT: 0,     // Mouse button left
  RIGHT: 1,    // Mouse button right
  MIDDLE: 2,   // Mouse button middle (pressed wheel)
  SIDE: 3,     // Mouse button side (advanced mouse device)
  EXTRA: 4,    // Mouse button extra (advanced mouse device)
  FORWARD: 5,  // Mouse button forward (advanced mouse device)
  BACK: 6,     // Mouse button back (advanced mouse device)
};

const KEY_MAP_ZERO = new Map();
const BUTTON_MAP_ZERO = new Map();
for (const label in KEY) {
  KEY_MAP_ZERO.set(KEY[label], false);
}
for (const label in BUTTON) {
  BUTTON_MAP_ZERO.set(BUTTON[label], false);
}

const KEY_FROM_CODE = new Map([
  ["Quote", KEY.APOSTROPHE],
  ["Comma", KEY.COMMA],
  ["Minus", KEY.MINUS],
  ["Period", KEY.PERIOD],
  ["Slash", KEY.SLASH],
  ["Semicolon", KEY.SEMICOLON],
  ["Equal", KEY.EQUAL],
  ["BracketLeft", KEY.LEFT_BRACKET],
  ["Backslash", KEY.BACKSLASH],
  ["BracketRight", KEY.RIGHT_BRACKET],
  ["Backquote", KEY.GRAVE],
  ["Space", KEY.SPACE],
  ["Escape", KEY.ESCAPE],
  ["Enter", KEY.ENTER],
  ["Tab", KEY.TAB],
  ["Backspace", KEY.BACKSPACE],
  ["Insert", KEY.INSERT],
  ["Delete", KEY.DELETE],
  ["ArrowRight", KEY.RIGHT],
  ["ArrowLeft", KEY.LEFT],
  ["ArrowDown", KEY.DOWN],
  ["ArrowUp", KEY.UP],
  ["PageUp", KEY.PAGE_UP],
  ["PageDown", KEY.PAGE_DOWN],
  ["Home", KEY.HOME],
  ["End", KEY.END],
  ["CapsLock", KEY.CAPS_LOCK],
  ["ScrollLock", KEY.SCROLL_LOCK],
  ["NumLock", KEY.NUM_LOCK],
  ["PrintScreen", KEY.PRINT_SCREEN],
  ["Pause", KEY.PAUSE],
  ["ShiftLeft", KEY.LEFT_SHIFT],
  ["ControlLeft", KEY.LEFT_CONTROL],
  ["AltLeft", KEY.LEFT_ALT],
  ["MetaLeft", KEY.LEFT_SUPER],
  ["ShiftRight", KEY.RIGHT_SHIFT],
  ["ControlRight", KEY.RIGHT_CONTROL],
  ["AltRight", KEY.RIGHT_ALT],
  ["MetaRight", KEY.RIGHT_SUPER],
  ["ContextMenu", KEY.KB_MENU],
  ["NumpadDecimal", KEY.KP_DECIMAL],
  ["NumpadDivide", KEY.KP_DIVIDE],
  ["NumpadMultiply", KEY.KP_MULTIPLY],
  ["NumpadSubtract", KEY.KP_SUBTRACT],
  ["NumpadAdd", KEY.KP_ADD],
  ["NumpadEnter", KEY.KP_ENTER],
  ["NumpadEqual", KEY.KP_EQUAL],
]);
for (let i = 0; i <= 9; ++i) {
  KEY_FROM_CODE.set(`Digit${i}`, KEY.ZERO + i);
  KEY_FROM_CODE.set(`Numpad${i}`, KEY.KP_0 + i);
}
for (let i = 0; i < 26; ++i) {
  KEY_FROM_CODE.set(`Key${String.fromCharCode(65 + i)}`, KEY.A + i);
}
for (let i = 1; i <= 12; ++i) {
  KEY_FROM_CODE.set(`F${i}`, KEY.F1 + i - 1);
}

// Keys whose default browser action (scrolling, focus change, ...) would get
// in the way of the program
const KEY_PREVENT_DEFAULT = new Set([
  KEY.SPACE, KEY.TAB, KEY.BACKSPACE,
  KEY.RIGHT, KEY.LEFT, KEY.DOWN, KEY.UP,
  KEY.PAGE_UP, KEY.PAGE_DOWN, KEY.HOME, KEY.END,
]);

// Maps MouseEvent.BUTTON to a BUTTON id
const BUTTON_FROM_DOM = new Map([
  [0, BUTTON.LEFT],
  [1, BUTTON.MIDDLE],
  [2, BUTTON.RIGHT],
  [3, BUTTON.SIDE],
  [4, BUTTON.EXTRA],
]);

// If you change AL_RATE you need change it also in gui.h
const AL_RATE = 44100;
// If you change AL_BATCH_SIZE you need change it also in gui.h
const AL_BATCH_SIZE = 1024;
// Number of batches the runtime keeps queued ahead of the AudioWorklet. This
// is the audio latency (in batches) added by the runtime: 2 batches is ~46ms
// at 44100Hz. Lower values risk underruns when the main thread stalls.
const AL_TARGET_BATCHES = 2;
// If you change AL_RING_BUFFER_CAPACITY you need change it also in
// wasm-run-lib-audio.js
const AL_RING_BUFFER_CAPACITY = 65;

const AL_AUDIO_PROCESSOR_SRC = `
// If you change AL_RING_BUFFER_CAPACITY you need change it also in wasm-run-lib.js
const AL_RING_BUFFER_CAPACITY = 65;
// While the ring buffer stays low, the request for samples is sent again
// every AL_REQUEST_RETRY render quanta (8 quanta of 128 frames is ~23ms at
// 44100Hz). This recovers from requests the main thread dropped (e.g. before
// the runtime started).
const AL_REQUEST_RETRY = 8;

function al_ring_buffer_read(ring_buffer, first_channel, second_channel) {
  const cap = AL_RING_BUFFER_CAPACITY;

  const head = new Uint32Array(ring_buffer, 0, 2);
  const body = new Float32Array(ring_buffer, 8, 256 * cap);
  const start = Atomics.load(head, 0);
  const end = Atomics.load(head, 1);

  if (start != end) {
    const first_chunk = body.subarray(256 * start + 0, 256 * start + 128);
    const second_chunk = body.subarray(256 * start + 128, 256 * start + 256);
    first_channel.set(first_chunk);
    second_channel.set(second_chunk);
    Atomics.store(head, 0, (start + 1) % cap);
  }
}

// Number of 128 frames chunks currently queued in the ring buffer
function al_ring_buffer_size(ring_buffer) {
  const cap = AL_RING_BUFFER_CAPACITY;
  const head = new Uint32Array(ring_buffer, 0, 2);
  const start = Atomics.load(head, 0);
  const end = Atomics.load(head, 1);
  return (end - start + cap) % cap;
}

class WasmAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.initialized = false;
    this.ring_buffer = null;
    // Samples are requested from the main thread when the number of queued
    // chunks is at or below this value
    this.low_water = 0;
    // Render quanta since the last request, -1 when no request is pending
    this.since_request = -1;
    this.port.onmessage = this.init.bind(this);
  }

  init(message) {
    this.ring_buffer = message.data.ring_buffer;
    this.low_water = message.data.low_water;
    this.initialized = true;
  }

  process(inputs, outputs, parameters) {
    if (this.initialized) {
      al_ring_buffer_read(this.ring_buffer, outputs[0][0], outputs[0][1]);

      if (al_ring_buffer_size(this.ring_buffer) > this.low_water) {
        this.since_request = -1;
      } else if (this.since_request < 0 || this.since_request >= AL_REQUEST_RETRY) {
        this.port.postMessage(null);
        this.since_request = 0;
      } else {
        this.since_request += 1;
      }
    }
    return true;
  }
}

registerProcessor('wasm-run-lib-audio', WasmAudioProcessor);
`;

function performance_time_to_wasm_time(time) {
  return BigInt(Math.round((performance.timeOrigin + time) * 1000));
}

function gl_create_shader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw gl.getShaderInfoLog(s);
  }
  return s;
}

function gl_create_program(gl, vsSrc, fsSrc) {
  const p = gl.createProgram();
  gl.attachShader(p, gl_create_shader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(p, gl_create_shader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw gl.getProgramInfoLog(p);
  }
  return p;
}

function al_ring_buffer_create() {
  return new SharedArrayBuffer(8 + 256 * 4 * AL_RING_BUFFER_CAPACITY);
}

function al_ring_buffer_write(ring_buffer, first_channel, second_channel) {
  const cap = AL_RING_BUFFER_CAPACITY;

  const head = new Uint32Array(ring_buffer, 0, 2)
  const body = new Float32Array(ring_buffer, 8, 256 * cap);
  const end = Atomics.load(head, 1);
  const start = Atomics.load(head, 0);

  if ((end + 1) % cap == start) {
    // NOTE: this is not completely safe but idc
    Atomics.store(head, 0, (start + 1) % cap);
  }
  body.set(first_channel, end * 256 + 0);
  body.set(second_channel, end * 256 + 128);
  Atomics.store(head, 1, (end + 1) % cap);
}

// Number of 128 frames chunks currently queued in the ring buffer
function al_ring_buffer_size(ring_buffer) {
  const cap = AL_RING_BUFFER_CAPACITY;
  const head = new Uint32Array(ring_buffer, 0, 2);
  const start = Atomics.load(head, 0);
  const end = Atomics.load(head, 1);
  return (end - start + cap) % cap;
}

class WasmAudioNode extends AudioWorkletNode {
  constructor(context, ring_buffer) {
    super(context, 'wasm-run-lib-audio', { outputChannelCount: [2] });
    this.ring_buffer = ring_buffer;
    // The AudioWorklet requests samples once there is room for a whole batch
    const chunks_per_batch = AL_BATCH_SIZE / 128;
    const low_water = (AL_TARGET_BATCHES - 1) * chunks_per_batch;
    this.port.postMessage({ ring_buffer: ring_buffer, low_water: low_water });
  }
}

/**
 * Here is how to use the WasmFile class along with the WasmRuntime class
 *
 * const file = new WasmFile();
 * const runtime = new WasmRuntime();
 * runtime.bind_file("/path/to/file", file);
 */
export class WasmFile {
  constructor(buffer) {
    this.bytes = new Uint8Array(buffer);
    this._size = this.bytes.length;
  }

  write(cursor, buffer) {
    if (cursor + buffer.length <= this._size) {
      this.bytes.set(buffer, cursor);
    } else if (cursor + buffer.length <= this.bytes.length) {
      this.bytes.set(buffer, cursor);
      this._size = cursor + buffer.length;
    } else {
      let new_length = this.bytes.length >= 64 ? 2 * this.bytes.length : 64;
      while (cursor + buffer.length > new_length) {
        new_length *= 2;
      }

      const new_bytes = this.bytes.buffer.transfer(new_length);
      this.bytes = new Uint8Array(new_bytes);
      this.bytes.set(buffer, cursor);
      this._size = cursor + buffer.length;
    }
    return buffer.length;
  }

  read(cursor, len) {
    if (cursor + len > this._size) {
      len = this._size - cursor;
    }
    return new Uint8Array(this.bytes.buffer, cursor, len);
  }

  size() {
    return this._size;
  }
}

/**
 * Manages the state of the wasm runtime
 *
 * Here is the lifetime of the wasm runtime class
 * 
 * const runtime = new WasmRuntime();
 * await runtime.init(fetch("module.wasm")); // Fetches the wasm sources and starts the wasm JIT
 * runtime.mount(canvas);                    // Creates the audio context and the canvas context necessary to run a gui
 * runtime.start(["flag1", "flag2"]);        // Calls the module main function
 * runtime.stop();                           // Stop the wasm runtime
 * runtime.unmount();                        // Cleanup
 */
export class WasmRuntime {
  // Path to 
  audio_processor_path

  // The wasm instance
  wasm;
  // Initial state of the wasm linear memory
  wasm_memory_snapshot;
  // The cli arguments to be passed to main encoded in utf8
  argv_encoded = [];
  // Main function return value
  return_code = 0;
  // Map files keyed by path
  fs = [];
  // This first file descriptor available
  fs_descriptor = 3;
  // The canvas html element
  canvas;
  // Identifies the current run
  run_id = -1;
  // Holds an unused run id
  run_id_counter = 0;
 
  // The webGL canvas context
  gl;
  // Array of webGL textures
  // The texture 0 is reserved as an empty/invalid texture
  gl_textures = new Array(1);
  
  // The audio context
  al;
  // SharedArrayBuffer that hold the ring buffer that feeds samples to the
  // AudioWorklet
  al_ring_buffer;
 
  // Mouse state
  mouse_state = {
    button: new Map(BUTTON_MAP_ZERO),
    x: 0,
    y: 0,
    wheel_x: 0,
    wheel_y: 0,
  };
  // Keyboard state
  keyboard_state = new Map(KEY_MAP_ZERO);
  // An AbortController to facilitate event listener cleanup
  input_listeners = new AbortController();

  async init(source) {
    this.wasm = await WebAssembly.instantiateStreaming(
      source,
      {
        env: {
          plat_log: this.plat_log.bind(this),
          plat_warn: this.plat_warn.bind(this),
          plat_error: this.plat_error.bind(this),
          plat_time: this.plat_time.bind(this),
          plat_memory_resize: this.plat_memory_resize.bind(this),
          plat_argc: this.plat_argc.bind(this),
          plat_argv_size: this.plat_argv_size.bind(this),
          plat_argv_fill: this.plat_argv_fill.bind(this),
          plat_report_return_code: this.plat_report_return_code.bind(this),

          fs_open: this.fs_open.bind(this),
          fs_write: this.fs_write.bind(this),
          fs_read: this.fs_read.bind(this),
          fs_size: this.fs_size.bind(this),

          gl_set_resolution: this.gl_set_resolution.bind(this),
          gl_get_resolution: this.gl_get_resolution.bind(this),
          gl_texture_create: this.gl_texture_create.bind(this),
          gl_texture_destroy: this.gl_texture_destroy.bind(this),
          gl_draw_sprite: this.gl_draw_sprite.bind(this),

          al_push_samples: this.al_push_samples.bind(this),

          input_is_key_down: this.input_is_key_down.bind(this),
          input_is_mouse_button_down: this.input_is_mouse_button_down.bind(this),
          input_get_mouse_position: this.input_get_mouse_position.bind(this),
          input_get_mouse_wheel: this.input_get_mouse_wheel.bind(this),

          runtime_start: this.runtime_start.bind(this),
        }
      }
    );

    const mem = this.wasm.instance.exports.memory;
    const linear_memory = new Uint8Array(mem.buffer);
    this.wasm_memory_snapshot = linear_memory.slice();
  }

  start(argv) {
    this.assert_init();

    if (this.run_id >= 0) {
      this.stop();
    }

    const encoder = new TextEncoder();
    this.argv_encoded = argv.map(arg => encoder.encode(arg));
    this.return_code = 1;

    this.wasm.instance.exports._start();
    return this.return_code;
  }

  stop() {
    this.assert_init();

    if (this.run_id >= 0) {
      this.run_id = -1;
      this.wasm.instance.exports.runtime_deinit_callback();
      // NOTE: we could flush the audio worklet if we were *really* dedicated
    }

    const mem = this.wasm.instance.exports.memory;
    const linear_memory = new Uint8Array(mem.buffer);
    linear_memory.set(this.wasm_memory_snapshot);
  }

  mount(canvas) {
    this.canvas = canvas;
    canvas.style.imageRendering = "pixelated";

    const signal = this.input_listeners.signal;
    window.addEventListener("keydown", (e) => this.input_handle_keydown(e), {signal: signal});
    window.addEventListener("keyup", (e) => this.input_handle_keyup(e), {signal: signal});
    window.addEventListener("blur", (e) => this.input_handle_blur(e), {signal: signal});
    window.addEventListener("mousemove", (e) => this.input_handle_mousemove(e), {signal: signal});
    canvas.addEventListener("mousedown", (e) => this.input_handle_mousedown(e), {signal: signal});
    window.addEventListener("mouseup", (e) => this.input_handle_mouseup(e), {signal: signal});
    canvas.addEventListener("contextmenu", (e) => this.input_handle_contextmenu(e), {signal: signal});
    canvas.addEventListener("wheel", (e) => this.input_handle_wheel(e), {signal: signal, passive: false});

    this.gl = this.gl_create();

    this.al_ring_buffer = al_ring_buffer_create();
    this.al = this.al_create();
    // NOTE: the browser require a user gesture (click, tap or keyboard) to
    // allow starting the audio context. iOS Safari only counts some events as
    // gestures (touchend, click, keydown), and can suspend or interrupt the
    // context later (backgrounding, phone calls), so the listeners stay armed
    // and resume the context whenever it is not running.
    const al_unlock = () => {
      if (this.al && this.al.state !== "running") {
        this.al.resume().catch(() => {});
      }
    };
    for (const type of ["keydown", "mousedown", "pointerdown", "touchend", "click"]) {
      window.addEventListener(type, al_unlock, {signal: signal, capture: true, passive: true});
    }
  }

  unmount() {
    this.assert_init();

    if (this.run_id >= 0) {
      this.stop();
    }

    this.input_listeners.abort();
    if (this.al) {
      this.al.close();
    }
  }

  bind_file(path, file) {
    this.fs.push({
      path: path,
      file: file,
      descriptor: this.fs_descriptor,
    });
    this.fs_descriptor += 1;
  }

  unbind_file(path) {
    let index = this.fs.findIndex((f) => f.path == path);
    if (index != -1) {
      this.fs.splice(index, 1);
      return true;
    } else {
      return false;
    }
  }

  assert_init() {
    if (this.wasm === undefined) {
      throw new Error("WasmRuntime: The method init should have been called beforehand");
    }
  }

  assert_init_and_mount() {
    if (this.wasm === undefined || this.gl === undefined || this.al === undefined) {
      throw new Error("WasmRuntime: The methods init and mount should have been called beforehand");
    }
  }

  // Platform /////////////////////////////////////////////////////////////////
  plat_log(buf, buf_len) {
    this.assert_init();
    const mem = this.wasm.instance.exports.memory;
    const decoder = new TextDecoder();
    const encoded_string = new Uint8Array(mem.buffer, buf, buf_len);
    const string = decoder.decode(encoded_string);
    console.log(string);
  }

  plat_warn(buf, buf_len) {
    this.assert_init();
    const mem = this.wasm.instance.exports.memory;
    const decoder = new TextDecoder();
    const encoded_string = new Uint8Array(mem.buffer, buf, buf_len);
    const string = decoder.decode(encoded_string);
    console.warn(string);
  }

  plat_error(buf, buf_len) {
    this.assert_init();
    const mem = this.wasm.instance.exports.memory;
    const decoder = new TextDecoder();
    const encoded_string = new Uint8Array(mem.buffer, buf, buf_len);
    const string = decoder.decode(encoded_string);
    console.error(string);
  }

  plat_time() {
    this.assert_init();
    return performance_time_to_wasm_time(performance.now());
  }

  plat_memory_resize(page_count) {
    this.assert_init();
    const wasm_page_size = 64 << 10;
    const mem = this.wasm.instance.exports.memory;
    const mem_page_count = Math.ceil(mem.buffer.byteLength / wasm_page_size);
    if (page_count > mem_page_count) {
      mem.grow(page_count - mem_page_count);
      return page_count;
    } else {
      return mem_page_count;
    }
  }

  plat_argc() {
    this.assert_init();
    return this.argv_encoded.length;
  }

  plat_argv_size() {
    this.assert_init();
    const argv = this.argv_encoded;
    let size = 0;
    for (let i = 0; i < argv.length; ++i) {
      size += argv[i].length + 1;
    }
    return size;
  }

  plat_argv_fill(argv_buf) {
    this.assert_init();
    const argv = this.argv_encoded;
    const mem = this.wasm.instance.exports.memory;
    let p = argv_buf;
    for (let i = 0; i < argv.length; ++i) {
      const dest = new Uint8Array(mem.buffer, p);
      dest.set(argv[i]);
      dest[argv[i].length] = 0;
      p += argv[i].length + 1;
    }
  }

  plat_report_return_code(code) {
    this.return_code = code;
  }

  // File System //////////////////////////////////////////////////////////////
  fs_open(path, path_len, create, append) {
    this.assert_init();
    const mem = this.wasm.instance.exports.memory;
    const decoder = new TextDecoder();
    const encoded_string = new Uint8Array(mem.buffer, path, path_len);
    const path_str = decoder.decode(encoded_string);
    let file = this.fs.find((f) => f.path == path_str);
    if (!file && create) {
      file = {
        path: path_str,
        file: new WasmFile(new Uint8Array()),
        descriptor: this.fs_descriptor,
        cursor: 0,
      };
      this.fs.push(file);
      this.fs_descriptor += 1;
    }
    if (!file) {
      return -1;
    }
    if (append) {
      file.cursor = file.file.size();
    } else {
      file.cursor = 0;
    }
    return file.descriptor;
  }

  fs_write(descriptor, buf, buf_len) {
    const file = this.fs.find((f) => f.descriptor == descriptor);
    if (file) {
      const mem = this.wasm.instance.exports.memory;
      const buffer = new Uint8Array(mem.buffer, buf, buf_len);
      const wrote = file.file.write(file.cursor, buffer);
      file.cursor += wrote;
      return wrote;
    } else {
      return 0;
    }
  }

  fs_read(descriptor, buf, buf_len) {
    const file = this.fs.find((f) => f.descriptor == descriptor);
    if (file) {
      const mem = this.wasm.instance.exports.memory;
      const buffer = new Uint8Array(mem.buffer, buf, buf_len);
      const read = file.file.read(file.cursor, buf_len);
      file.cursor += read.length;
      buffer.set(read);
      return read.length;
    } else {
      return 0;
    }
  }

  fs_size(descriptor) {
    const file = this.fs.find((f) => f.descriptor == descriptor);
    if (file) {
      return file.file.size();
    } else {
      return 0;
    }
  }

  // Graphics Library /////////////////////////////////////////////////////////
  gl_create() {
    this.assert_init();

    const gl = this.canvas.getContext("webgl", { alpha: false });
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);

    if (gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS < 1000) {
      console.warn("MAX_COMBINED_TEXTURE_IMAGE_UNITS is unusually low");
    }

    const vertex_shader = `
      attribute vec2 aPos;
      attribute vec2 aUV;
      varying vec2 vUV;
      void main() {
        vec2 pos = aPos * 2.0 - 1.0;
        gl_Position = vec4(pos * vec2(1, -1), 0, 1);
        vUV = aUV;
      }
    `;

    const fragment_shader = `
      precision mediump float;
      uniform sampler2D uTex;
      varying vec2 vUV;
      void main() {
        gl_FragColor = texture2D(uTex, vUV);
      }
    `;

    const program = gl_create_program(gl, vertex_shader, fragment_shader);
    gl.useProgram(program);

    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);

    const aPos = gl.getAttribLocation(program, "aPos");
    const aUV = gl.getAttribLocation(program, "aUV");
    gl.enableVertexAttribArray(aPos);
    gl.enableVertexAttribArray(aUV);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(aUV, 2, gl.FLOAT, false, 16, 8);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    gl.clearColor(0, 0, 0, 1);

    return gl;
  }

  gl_set_resolution(width, height) {
    this.assert_init_and_mount();
    this.canvas.width = width;
    this.canvas.height = height;
    this.gl.viewport(0, 0, width, height);
  }

  gl_get_resolution(width, height) {
    this.assert_init_and_mount();
    const mem = this.wasm.instance.exports.memory;
    const width_view = new DataView(mem.buffer, width, 4);
    const height_view = new DataView(mem.buffer, height, 4);
    width_view.setInt32(0, width, true);
    height_view.setInt32(0, height, true);
  }

  gl_texture_register(texture) {
    for (let i = 1; i < this.gl_textures.length; ++i) {
      if (this.gl_textures[i] == undefined) {
        this.gl_textures[i] = texture;
        return i;
      }
    }
    this.gl_textures.push(texture);
    return this.gl_textures.length - 1;
  }

  gl_texture_unregister(texture_id) {
    delete this.gl_textures[texture_id];
  }

  gl_texture_create(buf, width, height) {
    this.assert_init_and_mount();
    const mem = this.wasm.instance.exports.memory;
    const bytes = new Uint8ClampedArray(mem.buffer, buf, 4 * width * height);
    const image = new ImageData(bytes, width, height);

    const texture = this.gl.createTexture();
    this.gl.bindTexture(this.gl.TEXTURE_2D, texture);
    this.gl.texParameteri(this.gl.TEXTURE_2D, this.gl.TEXTURE_MIN_FILTER, this.gl.NEAREST);
    this.gl.texParameteri(this.gl.TEXTURE_2D, this.gl.TEXTURE_MAG_FILTER, this.gl.NEAREST);
    this.gl.texParameteri(this.gl.TEXTURE_2D, this.gl.TEXTURE_WRAP_S, this.gl.CLAMP_TO_EDGE);
    this.gl.texParameteri(this.gl.TEXTURE_2D, this.gl.TEXTURE_WRAP_T, this.gl.CLAMP_TO_EDGE);
    // I don't realy know what that line does
    this.gl.pixelStorei(this.gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    this.gl.texImage2D(this.gl.TEXTURE_2D, 0, this.gl.RGBA, this.gl.RGBA, this.gl.UNSIGNED_BYTE, image);

    return this.gl_texture_register({ handle: texture, width: width, height: height });
  }

  gl_texture_destroy(texture_id) {
    this.assert_init_and_mount();
    this.gl.deleteTexture(this.gl_textures[texture_id].handle);
    this.gl_texture_unregister(texture_id);
  }

  gl_draw_sprite(x, y, width, height, uv_x, uv_y, texture_id) {
    this.assert_init_and_mount();
    const texture = this.gl_textures[texture_id];
    this.gl.bindTexture(this.gl.TEXTURE_2D, texture.handle);

    const u0 = uv_x / texture.width;
    const v0 = uv_y / texture.height;
    const u1 = (uv_x + width) / texture.width;
    const v1 = (uv_y + height) / texture.height;

    x /= this.canvas.width;
    y /= this.canvas.height;
    width /= this.canvas.width;
    height /= this.canvas.height;

    const verts = new Float32Array([
      x, y, u0, v0,
      x + width, y, u1, v0,
      x, y + height, u0, v1,

      x, y + height, u0, v1,
      x + width, y, u1, v0,
      x + width, y + height, u1, v1,
    ]);

    this.gl.bufferData(this.gl.ARRAY_BUFFER, verts, this.gl.DYNAMIC_DRAW);
    this.gl.drawArrays(this.gl.TRIANGLES, 0, 6);
  }

  // Input Handling ///////////////////////////////////////////////////////////
  input_release_all_keys() {
    for (const id of this.keyboard_state.keys()) {
      this.keyboard_state.set(id, false);
    }
  }

  input_release_all_buttons() {
    for (const id of this.mouse_state.button.keys()) {
      this.mouse_state.button.set(id, false);
    }
  }

  input_handle_keydown(e) {
    const id = KEY_FROM_CODE.get(e.code);
    if (id === undefined) return;
    this.keyboard_state.set(id, true);
    if (KEY_PREVENT_DEFAULT.has(id) && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
    }
  }

  input_handle_keyup(e) {
    const id = KEY_FROM_CODE.get(e.code);
    if (id === undefined) return;
    this.keyboard_state.set(id, false);
    // On macOS no keyup is fired for keys released while Cmd is held, so they
    // would stay down forever
    if (id === KEY.LEFT_SUPER || id === KEY.RIGHT_SUPER) {
      this.input_release_all_keys();
    }
  }

  // Releases happening while the page is not focused are never reported
  input_handle_blur() {
    this.input_release_all_keys();
    this.input_release_all_buttons();
  }

  input_update_mouse_position(e) {
    // Mouse position in canvas pixels, even if the canvas is scaled by CSS
    const rect = this.canvas.getBoundingClientRect();
    this.mouse_state.x = (e.clientX - rect.left) * this.canvas.width / rect.width;
    this.mouse_state.y = (e.clientY - rect.top) * this.canvas.height / rect.height;
  }

  input_handle_mousemove(e) {
    this.input_update_mouse_position(e);
  }

  // Presses only count on the canvas, releases count anywhere so that a drag
  // ending outside the canvas still releases the button
  input_handle_mousedown(e) {
    this.input_update_mouse_position(e);
    const id = BUTTON_FROM_DOM.get(e.button);
    if (id === undefined) return;
    this.mouse_state.button.set(id, true);
    e.preventDefault();
  }

  input_handle_mouseup(e) {
    this.input_update_mouse_position(e);
    const id = BUTTON_FROM_DOM.get(e.button);
    if (id === undefined) return;
    this.mouse_state.button.set(id, false);
  }

  input_handle_contextmenu(e) {
    // Keep the right button usable
    e.preventDefault();
  }

  // Wheel movement is accumulated over a frame and reset after each render
  // callback. Like raylib, scrolling up / left is positive.
  input_handle_wheel(e) {
    // Scroll distance that counts as one wheel notch, per WheelEvent.deltaMode
    const wheel_notch = [100, 3, 1]; // pixel, line, page

    const notch = wheel_notch[e.deltaMode];
    this.mouse_state.wheel_x -= e.deltaX / notch;
    this.mouse_state.wheel_y -= e.deltaY / notch;
    e.preventDefault();
  }

  input_is_key_down(key) {
    this.assert_init_and_mount();
    return this.keyboard_state.get(key);
  }

  input_is_mouse_button_down(button) {
    this.assert_init_and_mount();
    return this.mouse_state.button.get(button);
  }

  input_get_mouse_position(x, y) {
    this.assert_init_and_mount();
    const mem = this.wasm.instance.exports.memory;
    const x_view = new DataView(mem.buffer, x, 4);
    const y_view = new DataView(mem.buffer, y, 4);
    x_view.setInt32(0, this.mouse_state.x, true);
    y_view.setInt32(0, this.mouse_state.y, true);
  }

  input_get_mouse_wheel(x, y) {
    this.assert_init_and_mount();
    const mem = this.wasm.instance.exports.memory;
    const x_view = new DataView(mem.buffer, x, 4);
    const y_view = new DataView(mem.buffer, y, 4);
    x_view.setInt32(0, this.mouse_state.wheel_x, true);
    y_view.setInt32(0, this.mouse_state.wheel_y, true);
  }

  // Audio Lib ////////////////////////////////////////////////////////////////
  al_create() {
    this.assert_init();
    // On iOS, Web Audio defaults to the "ambient" audio session, which the
    // ring/silent switch mutes. "playback" makes it behave like media playback.
    if (navigator.audioSession) {
      navigator.audioSession.type = "playback";
    }
    const al = new AudioContext({ sampleRate: AL_RATE });

    const processor_url = URL.createObjectURL(
      new Blob([AL_AUDIO_PROCESSOR_SRC], { type: 'text/javascript' })
    );
    al.audioWorklet.addModule(processor_url).then(() => {
      const node = new WasmAudioNode(al, this.al_ring_buffer);
      node.port.onmessage = () => this.runtime_audio_callback();
      node.connect(al.destination);
    });

    return al;
  }

  // pushes AL_BATCH_SIZE audio samples from each channels to the host
  // `first_channel` and `second_channel` can be equal
  al_push_samples(first_channel, second_channel) {
    this.assert_init_and_mount();
    const mem = this.wasm.instance.exports.memory;
    const first_channel_samples = new Float32Array(mem.buffer, first_channel, AL_BATCH_SIZE);
    const second_channel_samples = new Float32Array(mem.buffer, second_channel, AL_BATCH_SIZE);
    for (let i = 0; i < AL_BATCH_SIZE/128; ++i) {
      al_ring_buffer_write(
        this.al_ring_buffer,
        first_channel_samples.subarray(i*128, i*128 + 128),
        second_channel_samples.subarray(i*128, i*128 + 128)
      );
    }
  }

  // Runtime //////////////////////////////////////////////////////////////////
  runtime_start(width, height) {
    this.assert_init_and_mount();
    this.gl_set_resolution(width, height);
    this.wasm.instance.exports.runtime_init_callback();
    requestAnimationFrame(() => this.runtime_render_callback(this.run_id));

    this.run_id = this.run_id_counter;
    this.run_id_counter += 1;
  }

  runtime_render_callback(run_id) {
    if (this.run_id != run_id) return;
    this.gl.clear(this.gl.COLOR_BUFFER_BIT);
    this.wasm.instance.exports.runtime_render_callback(this.plat_time());
    this.mouse_state.wheel_x = 0;
    this.mouse_state.wheel_y = 0;

    requestAnimationFrame(() => this.runtime_render_callback(run_id));
  }

  // Called when the AudioWorklet requests samples. Produces only enough to
  // keep AL_TARGET_BATCHES queued.
  runtime_audio_callback() {
    if (this.run_id < 0) return;

    const chunks_per_batch = AL_BATCH_SIZE / 128;
    const target_chunks = AL_TARGET_BATCHES * chunks_per_batch;
    while (al_ring_buffer_size(this.al_ring_buffer) + chunks_per_batch <= target_chunks) {
      this.wasm.instance.exports.runtime_audio_callback(this.plat_time());
    }
  }
}
