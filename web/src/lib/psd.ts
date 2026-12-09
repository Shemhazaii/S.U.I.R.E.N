// Layered PSD export for the editor (Koharu-style).
// Delegates the actual Photoshop-format writing to ag-psd (MIT) — battle-tested
// against real Photoshop files — we only assemble per-block transparent canvases.

export interface PsdLayer {
  name: string;
  left: number;
  top: number;
  canvas: HTMLCanvasElement;
}

export async function buildPsd(
  docW: number,
  docH: number,
  layers: PsdLayer[],
  flattened: HTMLCanvasElement,
): Promise<Blob> {
  const { writePsd } = await import('ag-psd');
  const buffer = writePsd(
    {
      width: docW,
      height: docH,
      channels: 4,
      canvas: flattened,
      // ag-psd children order: first item = bottom layer (raw PSD order),
      // which matches our block draw order + background first.
      children: layers.map((l) => ({
        name: l.name,
        left: l.left,
        top: l.top,
        canvas: l.canvas,
      })),
    },
    { generateThumbnail: false, noBackground: false },
  );
  return new Blob([buffer], { type: 'image/vnd.adobe.photoshop' });
}
