---
layout: ../../layouts/BaseLayout.astro
title: "Reverse vs. Vectorized Forward AD: A Performance Exploration in C"
description: "Performance comparison of reverse mode and vectorized forward mode automatic differentiation in C++. Includes benchmarks on polynomial fitting, cache-aware optimizations, and implementation details."
---

Article

<wasm-runtime src="/assets/synth.wasm" args="-dls gm.dls -midi pirate.midi">
  <wasm-file path="gm.dls" src="/assets/gm.dls"></wasm-file>
  <wasm-file path="pirate.midi" src="/assets/pirate.midi"></wasm-file>
  <wasm-file path="open.midi" src="/assets/open.midi"></wasm-file>
  <wasm-file path="music1.midi" src="/assets/music1.midi"></wasm-file>
  <wasm-file path="music2.midi" src="/assets/music2.midi"></wasm-file>
  <wasm-file path="music3.midi" src="/assets/music3.midi"></wasm-file>
  <wasm-file path="music4.midi" src="/assets/music4.midi"></wasm-file>
  <wasm-file path="music5.midi" src="/assets/music5.midi"></wasm-file>
  <wasm-file path="music6.midi" src="/assets/music6.midi"></wasm-file>
  <wasm-file path="music7.midi" src="/assets/music7.midi"></wasm-file>
  <wasm-file path="music8.midi" src="/assets/music8.midi"></wasm-file>
  <wasm-file path="music9.midi" src="/assets/music9.midi"></wasm-file>
  <wasm-file path="lost.midi" src="/assets/lost.midi"></wasm-file>
  <wasm-file path="won.midi" src="/assets/won.midi"></wasm-file>
</wasm-runtime>

<script type="module" src="/src/components/wasm-runtime.js"></script>
