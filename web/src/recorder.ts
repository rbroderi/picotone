/** Records GPU work (dispatches, copies, clears) with per-op uniforms in an arena; shared by the engines. */

import { type Kernel } from './gpu.js';
import { UNIFORM_SLOT } from './shaders.js';

export type Op =
  | {
      readonly kind: 'dispatch';
      readonly kernel: Kernel;
      readonly group: GPUBindGroup;
      readonly wg: readonly [number, number, number];
      readonly dyn?: number;
      readonly label: string;
    }
  | { readonly kind: 'copy'; readonly src: GPUBuffer; readonly srcOff: number; readonly dst: GPUBuffer; readonly dstOff: number; readonly size: number }
  | { readonly kind: 'clear'; readonly buf: GPUBuffer };

export const MAX_SLOTS = 2048;

/** Records one command buffer's worth of work, with per-op uniforms in an arena. */
export class Recorder {
  readonly ops: Op[] = [];
  /** Label attached to the following dispatches (for profiling). */
  tag = '';
  private slots = 0;
  private readonly data = new ArrayBuffer(MAX_SLOTS * UNIFORM_SLOT);
  private readonly u32 = new Uint32Array(this.data);
  private readonly f32 = new Float32Array(this.data);

  constructor(
    private readonly device: GPUDevice,
    private readonly arena: GPUBuffer,
  ) {}

  /** Stores uniforms; entries given as `{ f: value }` are written as f32. */
  uniform(values: readonly (number | { readonly f: number })[]): GPUBufferBinding {
    if (this.slots >= MAX_SLOTS) throw new Error('uniform arena exhausted');
    const base = (this.slots * UNIFORM_SLOT) / 4;
    values.forEach((v, i) => {
      if (typeof v === 'number') this.u32[base + i] = v;
      else this.f32[base + i] = v.f;
    });
    const binding = { buffer: this.arena, offset: this.slots * UNIFORM_SLOT, size: UNIFORM_SLOT };
    this.slots++;
    return binding;
  }

  group(kernel: Kernel, resources: readonly GPUBufferBinding[]): GPUBindGroup {
    return this.device.createBindGroup({
      layout: kernel.layout,
      entries: resources.map((resource, binding) => ({ binding, resource })),
    });
  }

  dispatch(
    kernel: Kernel,
    params: readonly (number | { readonly f: number })[],
    buffers: readonly GPUBuffer[],
    wg: readonly [number, number, number],
  ): void {
    const group = this.group(kernel, [this.uniform(params), ...buffers.map((buffer) => ({ buffer }))]);
    this.ops.push({ kind: 'dispatch', kernel, group, wg, label: `${kernel.label}:${this.tag}` });
  }

  dispatchDynamic(kernel: Kernel, group: GPUBindGroup, dyn: number, wg: readonly [number, number, number]): void {
    this.ops.push({ kind: 'dispatch', kernel, group, wg, dyn, label: `${kernel.label}:${this.tag}` });
  }

  copy(src: GPUBuffer, srcOff: number, dst: GPUBuffer, dstOff: number, size: number): void {
    if (size > 0) this.ops.push({ kind: 'copy', src, srcOff, dst, dstOff, size });
  }

  clear(buf: GPUBuffer): void {
    this.ops.push({ kind: 'clear', buf });
  }

  /**
   * Encodes the recorded work. With `timestamps`, every dispatch gets its own
   * pass with begin/end timestamps; the returned labels name each pair.
   */
  encode(encoder: GPUCommandEncoder, timestamps?: GPUQuerySet): string[] {
    this.device.queue.writeBuffer(this.arena, 0, this.data, 0, Math.max(1, this.slots) * UNIFORM_SLOT);
    let pass: GPUComputePassEncoder | null = null;
    let current: GPUComputePipeline | null = null;
    const labels: string[] = [];
    for (const op of this.ops) {
      if (op.kind === 'dispatch') {
        if (timestamps && labels.length * 2 + 2 <= timestamps.count) {
          if (pass) pass.end();
          pass = encoder.beginComputePass({
            timestampWrites: {
              querySet: timestamps,
              beginningOfPassWriteIndex: labels.length * 2,
              endOfPassWriteIndex: labels.length * 2 + 1,
            },
          });
          labels.push(op.label);
          current = null;
        } else if (!pass) {
          pass = encoder.beginComputePass();
          current = null;
        }
        if (current !== op.kernel.pipeline) {
          pass.setPipeline(op.kernel.pipeline);
          current = op.kernel.pipeline;
        }
        if (op.dyn === undefined) pass.setBindGroup(0, op.group);
        else pass.setBindGroup(0, op.group, [op.dyn]);
        pass.dispatchWorkgroups(op.wg[0], op.wg[1], op.wg[2]);
      } else {
        if (pass) {
          pass.end();
          pass = null;
        }
        if (op.kind === 'copy') encoder.copyBufferToBuffer(op.src, op.srcOff, op.dst, op.dstOff, op.size);
        else encoder.clearBuffer(op.buf);
      }
    }
    if (pass) pass.end();
    return labels;
  }
}

export function gridGroups(total: number): number {
  return Math.max(1, Math.min(4096, Math.ceil(total / 256)));
}
