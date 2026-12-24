// Forwards uploads to the Flask API, so the browser never needs its address.
export const dynamic = "force-dynamic";

// The first request can be slow because the backend loads the model.
const TIMEOUT_MS = 120_000;

export async function POST(request: Request): Promise<Response> {
  const backendUrl = process.env.BACKEND_URL ?? "http://127.0.0.1:5000";

  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return Response.json({ error: "Expected a form upload" }, { status: 400 });
  }

  try {
    const response = await fetch(`${backendUrl}/api/predict`, {
      method: "POST",
      body: form,
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    return Response.json(await response.json(), { status: response.status });
  } catch (error) {
    console.error("Could not get a prediction from the backend", error);
    return Response.json(
      { error: "The classifier is not available right now. Try again in a moment." },
      { status: 502 },
    );
  }
}
