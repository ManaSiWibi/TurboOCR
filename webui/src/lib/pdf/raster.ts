// Small raster helpers shared by image ingest and PDF rendering. Rasters are
// PNG or JPEG, which both OCR input and searchable-PDF embedding accept.

export function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("image decode failed"));
    img.src = url;
  });
}

async function encodeCanvas(
  canvas: HTMLCanvasElement,
  type: string,
  quality?: number,
): Promise<{ bytes: ArrayBuffer; url: string }> {
  const blob: Blob = await new Promise((resolve, reject) =>
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("canvas toBlob failed"))),
      type,
      quality,
    ),
  );
  return { bytes: await blob.arrayBuffer(), url: URL.createObjectURL(blob) };
}

export const canvasToPng = (canvas: HTMLCanvasElement) => encodeCanvas(canvas, "image/png");
export const canvasToJpeg = (canvas: HTMLCanvasElement) => encodeCanvas(canvas, "image/jpeg", 0.92);
