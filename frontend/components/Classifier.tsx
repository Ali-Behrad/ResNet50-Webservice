"use client";

import { useEffect, useRef, useState } from "react";
import type { DragEvent, FormEvent } from "react";
import { ACCEPTED_TYPES, MODELS, classify, validateFile } from "@/lib/api";
import type { ModelId, Prediction } from "@/lib/api";

const readable = (label: string) => label.replaceAll("_", " ");
const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

export default function Classifier() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [model, setModel] = useState<ModelId>("resnet");
  const [predictions, setPredictions] = useState<Prediction[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const request = useRef<AbortController | null>(null);

  // Release the preview's memory when the image changes or the page closes.
  useEffect(() => {
    if (!previewUrl) return;
    return () => URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  useEffect(() => () => request.current?.abort(), []);

  // A result only describes the image and model it came from.
  function clearResult() {
    request.current?.abort();
    request.current = null;
    setLoading(false);
    setPredictions(null);
    setError(null);
  }

  function chooseFile(chosen: File | undefined) {
    if (!chosen) return;
    clearResult();
    const problem = validateFile(chosen);
    setError(problem);
    setFile(problem ? null : chosen);
    setPreviewUrl(problem ? null : URL.createObjectURL(chosen));
  }

  function handleDrop(event: DragEvent) {
    event.preventDefault();
    chooseFile(event.dataTransfer.files[0]);
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!file) return;

    clearResult();
    const controller = new AbortController();
    request.current = controller;
    setLoading(true);
    try {
      const result = await classify(file, model, controller.signal);
      if (!controller.signal.aborted) setPredictions(result);
    } catch (cause) {
      if (!controller.signal.aborted) {
        setError(cause instanceof Error ? cause.message : "Something went wrong. Try again.");
      }
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }

  return (
    <form onSubmit={handleSubmit}>
      <label
        className="picker"
        onDragOver={(event) => event.preventDefault()}
        onDrop={handleDrop}
      >
        <input
          type="file"
          accept={ACCEPTED_TYPES.join(",")}
          onChange={(event) => {
            chooseFile(event.target.files?.[0]);
            event.target.value = ""; // lets the same file be chosen again
          }}
        />
        {previewUrl ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={previewUrl} alt={`Preview of ${file?.name}`} />
        ) : (
          <span>
            <strong>Choose an image</strong> or drop one here
            <small>JPEG, PNG or WebP, up to 10 MB</small>
          </span>
        )}
      </label>

      <div className="controls">
        <fieldset>
          <legend>Model</legend>
          {MODELS.map(({ id, name }) => (
            <label key={id}>
              <input
                type="radio"
                name="model"
                value={id}
                checked={model === id}
                onChange={() => {
                  clearResult();
                  setModel(id);
                }}
              />
              {name}
            </label>
          ))}
        </fieldset>
        <button type="submit" disabled={!file || loading}>
          {loading ? "Classifying" : "Classify image"}
        </button>
      </div>

      <div aria-live="polite">
        {loading && <p className="note">The first request takes longer while the model loads.</p>}
        {error && <p className="error">{error}</p>}
        {predictions && (
          <ol className="results">
            {predictions.map(({ label, confidence }) => (
              <li key={label}>
                <span>{readable(label)}</span>
                <span>{percent(confidence)}</span>
                <div className="bar" aria-hidden="true">
                  <div style={{ width: percent(confidence) }} />
                </div>
              </li>
            ))}
          </ol>
        )}
      </div>
    </form>
  );
}
