import React, { useEffect, useRef, useState } from "react";
import { prefersReducedMotion } from "../motion.js";
import {
  CORE_PALETTES,
  NEURAL_FRAGMENT_SHADER,
  NEURAL_VERTEX_SHADER,
  dampValue,
  resolveCoreTier,
  stateVisualProfile,
} from "../neural-core.js";

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function createProgram(gl, vsSource, fsSource) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const program = gl.createProgram();
  if (!program) return null;
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }
  return program;
}

function detectWebGL2Support() {
  if (typeof document === "undefined") return false;
  try {
    const probe = document.createElement("canvas");
    const gl = probe.getContext("webgl2", { powerPreference: "low-power" });
    if (!gl) return false;
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return true;
  } catch {
    return false;
  }
}

let cachedWebGL2Support = null;
function hasWebGL2() {
  if (cachedWebGL2Support === null) {
    cachedWebGL2Support = detectWebGL2Support();
  }
  return cachedWebGL2Support;
}

// Procedural 3D Neural Orb & Gyroscopic Synapse Field.
// Starts after first paint, pauses completely when hidden/offscreen/reduced,
// disposes its WebGL2 context on unmount, and falls back to CSS 3D cleanly.
export default function NeuralCore({
  kind = "dock",
  state = "ready",
  motion = true,
}) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const stateRef = useRef(state);
  stateRef.current = state;

  const [reduced, setReduced] = useState(prefersReducedMotion);
  const [paused, setPaused] = useState(false);
  const [glFailed, setGlFailed] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return undefined;
    const mql = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => setReduced(mql.matches);
    onChange();
    mql.addEventListener("change", onChange);
    return () => mql.removeEventListener("change", onChange);
  }, []);

  const tier = resolveCoreTier({
    motion,
    reduced,
    webgl2: !glFailed && hasWebGL2(),
    cores: typeof navigator !== "undefined" ? navigator.hardwareConcurrency : undefined,
    saveData: typeof navigator !== "undefined" && navigator.connection?.saveData === true,
  });

  useEffect(() => {
    if (tier !== "webgl2") {
      setPaused(tier === "static");
      return undefined;
    }

    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return undefined;

    let disposed = false;
    let rafId = 0;
    let initRafId = 0;
    let gl = null;
    let program = null;
    let vao = null;
    let inView = true;

    const pointerTarget = { x: 0, y: 0 };
    const pointerSmooth = { x: 0, y: 0 };
    const live = { ...stateVisualProfile(stateRef.current) };
    let isDark = document.documentElement.dataset.theme === "dark" ? 1 : 0;
    let darkSmooth = isDark;
    let simTime = 0;
    let lastTs = 0;

    const stopLoop = () => {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
    };

    const syncRunState = () => {
      const shouldRun = !disposed && inView && !document.hidden && gl && !gl.isContextLost();
      setPaused(!shouldRun);
      if (shouldRun && !rafId) {
        lastTs = 0;
        rafId = requestAnimationFrame(render);
      } else if (!shouldRun) {
        stopLoop();
      }
    };

    let uniforms = null;
    const resize = () => {
      if (!gl || !wrap) return;
      const rect = wrap.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const w = Math.max(1, Math.round(rect.width * dpr));
      const h = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
    };

    function render(ts) {
      rafId = 0;
      if (disposed || !gl || !program || !uniforms) return;
      const dt = lastTs ? Math.min(0.05, (ts - lastTs) / 1000) : 1 / 60;
      lastTs = ts;

      const target = stateVisualProfile(stateRef.current);
      live.speed = dampValue(live.speed, target.speed, 5, dt);
      live.energy = dampValue(live.energy, target.energy, 5, dt);
      live.turbulence = dampValue(live.turbulence, target.turbulence, 5, dt);
      live.rim = dampValue(live.rim, target.rim, 5, dt);
      live.pulse = dampValue(live.pulse, target.pulse, 5, dt);
      live.alert = dampValue(live.alert, target.alert, 6, dt);
      pointerSmooth.x = dampValue(pointerSmooth.x, pointerTarget.x, 7, dt);
      pointerSmooth.y = dampValue(pointerSmooth.y, pointerTarget.y, 7, dt);
      darkSmooth = dampValue(darkSmooth, isDark, 6, dt);

      simTime += dt * live.speed;

      const mixChannel = (a, b, t) => a + (b - a) * t;
      const mixVec3 = (a, b, t) => [
        mixChannel(a[0], b[0], t),
        mixChannel(a[1], b[1], t),
        mixChannel(a[2], b[2], t),
      ];
      const pal = {
        primary: mixVec3(CORE_PALETTES.light.primary, CORE_PALETTES.dark.primary, darkSmooth),
        secondary: mixVec3(CORE_PALETTES.light.secondary, CORE_PALETTES.dark.secondary, darkSmooth),
        accent: mixVec3(CORE_PALETTES.light.accent, CORE_PALETTES.dark.accent, darkSmooth),
        alert: mixVec3(CORE_PALETTES.light.alert, CORE_PALETTES.dark.alert, darkSmooth),
      };

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(program);
      gl.bindVertexArray(vao);

      gl.uniform2f(uniforms.uResolution, canvas.width, canvas.height);
      gl.uniform1f(uniforms.uTime, simTime);
      gl.uniform2f(uniforms.uPointer, pointerSmooth.x, pointerSmooth.y);
      gl.uniform1f(uniforms.uEnergy, live.energy);
      gl.uniform1f(uniforms.uTurbulence, live.turbulence);
      gl.uniform1f(uniforms.uRim, live.rim);
      gl.uniform1f(uniforms.uPulse, live.pulse);
      gl.uniform1f(uniforms.uAlert, live.alert);
      gl.uniform1f(uniforms.uDark, darkSmooth);
      gl.uniform3fv(uniforms.uColPrimary, pal.primary);
      gl.uniform3fv(uniforms.uColSecondary, pal.secondary);
      gl.uniform3fv(uniforms.uColAccent, pal.accent);
      gl.uniform3fv(uniforms.uColAlert, pal.alert);

      gl.drawArrays(gl.TRIANGLES, 0, 3);

      if (!disposed && inView && !document.hidden) {
        rafId = requestAnimationFrame(render);
      }
    }

    const onPointerMove = (event) => {
      if (event.pointerType === "touch") return;
      const rect = wrap.getBoundingClientRect();
      if (!(rect.width > 0) || !(rect.height > 0)) return;
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      const scale = Math.max(220, Math.max(rect.width, rect.height) * 1.6);
      pointerTarget.x = Math.max(-1, Math.min(1, (event.clientX - cx) / scale));
      pointerTarget.y = Math.max(-1, Math.min(1, -(event.clientY - cy) / scale));
    };

    const onPointerLeave = () => {
      pointerTarget.x = 0;
      pointerTarget.y = 0;
    };

    const onContextLost = (event) => {
      event.preventDefault();
      stopLoop();
      setGlFailed(true);
    };

    // Defer WebGL2 context initialization until after first paint so LCP is never delayed.
    initRafId = requestAnimationFrame(() => {
      if (disposed) return;
      try {
        gl = canvas.getContext("webgl2", {
          alpha: true,
          premultipliedAlpha: true,
          antialias: false,
          depth: false,
          stencil: false,
          powerPreference: "low-power",
        });
      } catch {
        gl = null;
      }
      if (!gl) {
        setGlFailed(true);
        return;
      }

      program = createProgram(gl, NEURAL_VERTEX_SHADER, NEURAL_FRAGMENT_SHADER);
      if (!program) {
        gl.getExtension("WEBGL_lose_context")?.loseContext();
        gl = null;
        setGlFailed(true);
        return;
      }

      vao = gl.createVertexArray();
      uniforms = {
        uResolution: gl.getUniformLocation(program, "uResolution"),
        uTime: gl.getUniformLocation(program, "uTime"),
        uPointer: gl.getUniformLocation(program, "uPointer"),
        uEnergy: gl.getUniformLocation(program, "uEnergy"),
        uTurbulence: gl.getUniformLocation(program, "uTurbulence"),
        uRim: gl.getUniformLocation(program, "uRim"),
        uPulse: gl.getUniformLocation(program, "uPulse"),
        uAlert: gl.getUniformLocation(program, "uAlert"),
        uDark: gl.getUniformLocation(program, "uDark"),
        uColPrimary: gl.getUniformLocation(program, "uColPrimary"),
        uColSecondary: gl.getUniformLocation(program, "uColSecondary"),
        uColAccent: gl.getUniformLocation(program, "uColAccent"),
        uColAlert: gl.getUniformLocation(program, "uColAlert"),
      };

      resize();
      syncRunState();
    });

    const resizeObs = typeof ResizeObserver === "function" ? new ResizeObserver(resize) : null;
    resizeObs?.observe(wrap);

    const intersectObs =
      typeof IntersectionObserver === "function"
        ? new IntersectionObserver(
            (entries) => {
              inView = entries.some((entry) => entry.isIntersecting);
              syncRunState();
            },
            { threshold: 0.01 },
          )
        : null;
    intersectObs?.observe(wrap);

    const themeObs =
      typeof MutationObserver === "function"
        ? new MutationObserver(() => {
            isDark = document.documentElement.dataset.theme === "dark" ? 1 : 0;
          })
        : null;
    themeObs?.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    window.addEventListener("blur", onPointerLeave);
    document.addEventListener("visibilitychange", syncRunState);
    canvas.addEventListener("webglcontextlost", onContextLost);

    return () => {
      disposed = true;
      cancelAnimationFrame(initRafId);
      stopLoop();
      resizeObs?.disconnect();
      intersectObs?.disconnect();
      themeObs?.disconnect();
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("blur", onPointerLeave);
      document.removeEventListener("visibilitychange", syncRunState);
      canvas.removeEventListener("webglcontextlost", onContextLost);
      if (gl) {
        try {
          if (vao) gl.deleteVertexArray(vao);
          if (program) gl.deleteProgram(program);
          gl.getExtension("WEBGL_lose_context")?.loseContext();
        } catch {
          // Ignore teardown errors on already-lost contexts.
        }
      }
    };
  }, [tier]);

  return (
    <div
      ref={wrapRef}
      className={`neural-core neural-core-${kind}`}
      data-tier={tier}
      data-state={state}
      data-paused={String(paused || tier === "static")}
      aria-hidden="true"
    >
      <div className="neural-core-fallback">
        <span className="neural-orbit orbit-1" />
        <span className="neural-orbit orbit-2" />
        <span className="neural-sphere" />
      </div>
      {tier === "webgl2" && <canvas ref={canvasRef} className="neural-core-canvas" />}
    </div>
  );
}
