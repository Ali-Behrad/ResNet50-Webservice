export const MODELS = [
  { id: "resnet", name: "ResNet50" },
  { id: "vgg", name: "VGG16" },
] as const;

export type ModelId = (typeof MODELS)[number]["id"];

export interface Prediction {
  label: string;
  confidence: number;
}

export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const MAX_UPLOAD_MB = 10;

/** Returns a message when the file cannot be used, otherwise null. */
export function validateFile(file: File): string | null {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return "Choose a JPEG, PNG or WebP image.";
  }
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    return `Choose an image smaller than ${MAX_UPLOAD_MB} MB.`;
  }
  return null;
}

export async function classify(
  file: File,
  model: ModelId,
  signal: AbortSignal,
): Promise<Prediction[]> {
  const form = new FormData();
  form.append("image", file);
  form.append("model", model);

  const response = await fetch("/api/predict", { method: "POST", body: form, signal });
  const body = await response.json().catch(() => null);
  if (!response.ok || !body?.predictions) {
    throw new Error(body?.error ?? "Something went wrong. Try again.");
  }
  return body.predictions;
}
