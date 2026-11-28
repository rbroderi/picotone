/// <reference types="@webgpu/types" />
/** WebGPU availability checks, device acquisition and small pipeline helpers. */

export class WebGpuUnavailableError extends Error {
  override name = 'WebGpuUnavailableError';
}

export interface WebGpuAvailability {
  readonly available: boolean;
  /** Human-readable reason when unavailable, else an empty string. */
  readonly reason: string;
}

/**
 * Cheap synchronous check: is the WebGPU API exposed here at all?
 * A `true` result can still fail at adapter request time; use
 * {@link checkWebGpu} for a definitive answer.
 */
export function isWebGpuAvailable(): WebGpuAvailability {
  if (typeof navigator === 'undefined') {
    return { available: false, reason: 'no navigator object (not running in a browser)' };
  }
  if (typeof isSecureContext !== 'undefined' && !isSecureContext) {
    return {
      available: false,
      reason:
        'WebGPU requires a secure context (HTTPS or http://localhost); this page was opened over plain HTTP from another host',
    };
  }
  if (!('gpu' in navigator) || navigator.gpu === undefined) {
    return { available: false, reason: 'this browser does not expose WebGPU (navigator.gpu is missing)' };
  }
  return { available: true, reason: '' };
}

/** Asynchronous check that also requests an adapter. */
export async function checkWebGpu(): Promise<WebGpuAvailability> {
  const quick = isWebGpuAvailable();
  if (!quick.available) return quick;
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { available: false, reason: 'no WebGPU adapter is available (GPU blocklisted or disabled)' };
    return { available: true, reason: '' };
  } catch (e) {
    return { available: false, reason: `requesting a WebGPU adapter failed: ${String(e)}` };
  }
}

/**
 * Requests a device with buffer limits large enough for the decoder's activations, from `adapter` when given
 * (else a high-performance adapter is requested).
 */
export async function requestDevice(given?: GPUAdapter): Promise<GPUDevice> {
  let adapter = given ?? null;
  if (!adapter) {
    const quick = isWebGpuAvailable();
    if (!quick.available) throw new WebGpuUnavailableError(quick.reason);
    adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  }
  if (!adapter) throw new WebGpuUnavailableError('no WebGPU adapter is available (GPU blocklisted or disabled)');
  const want = 1 << 30;
  const requiredFeatures: GPUFeatureName[] = adapter.features.has('timestamp-query') ? ['timestamp-query'] : [];
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(want, adapter.limits.maxStorageBufferBindingSize),
      maxBufferSize: Math.min(want, adapter.limits.maxBufferSize),
    },
  });
  return device;
}

/**
 * Validation and out-of-memory scopes around one stretch of synchronous GPU calls. Error scopes are per
 * device, so a scope must never stay open across an `await`: another engine on the same device would push
 * and pop in between and take this one's errors. Open it, make the calls, and `close()` before awaiting;
 * the returned promise says whether those calls failed (await it before using their output).
 */
export class ErrorScope {
  private closed: Promise<Error | null> | null = null;

  private constructor(private readonly device: GPUDevice) {
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
  }

  static open(device: GPUDevice): ErrorScope {
    return new ErrorScope(device);
  }

  /** Pops both scopes (once; later calls return the same promise). Resolves with the first error, or null. */
  close(): Promise<Error | null> {
    if (!this.closed) {
      const oom = this.device.popErrorScope();
      const invalid = this.device.popErrorScope();
      this.closed = Promise.all([oom, invalid]).then(
        ([o, v]) =>
          o ? new Error(`GPU out of memory: ${o.message}`) : v ? new Error(`WebGPU validation error: ${v.message}`) : null,
        (e: unknown) => (e instanceof Error ? e : new Error(String(e))),
      );
    }
    return this.closed;
  }
}

/** Throws the first error any of `scopes` reported. */
export async function throwScopeErrors(scopes: readonly Promise<Error | null>[]): Promise<void> {
  for (const error of await Promise.all(scopes)) if (error) throw error;
}

export type BindingKind ='uniform' | 'uniform-dynamic' | 'read' | 'rw';

export interface Kernel {
  readonly label: string;
  readonly pipeline: GPUComputePipeline;
  readonly layout: GPUBindGroupLayout;
}

export function makeKernel(
  device: GPUDevice,
  label: string,
  code: string,
  bindings: readonly BindingKind[],
  constants?: Record<string, number>,
): Kernel {
  const layout = device.createBindGroupLayout({
    label,
    entries: bindings.map((kind, binding) => ({
      binding,
      visibility: GPUShaderStage.COMPUTE,
      buffer:
        kind === 'uniform'
          ? { type: 'uniform' as const }
          : kind === 'uniform-dynamic'
            ? { type: 'uniform' as const, hasDynamicOffset: true }
            : kind === 'read'
              ? { type: 'read-only-storage' as const }
              : { type: 'storage' as const },
    })),
  });
  const module = device.createShaderModule({ label, code });
  const compute: GPUProgrammableStage = constants
    ? { module, entryPoint: 'main', constants }
    : { module, entryPoint: 'main' };
  const pipeline = device.createComputePipeline({
    label,
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute,
  });
  return { label, pipeline, layout };
}
