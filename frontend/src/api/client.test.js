import { describe, expect, it } from "vitest";
import { ApiError, normalizeError } from "./client";

describe("normalizeError", () => {
  it("maps the backend error envelope", () => {
    const err = normalizeError({
      response: {
        status: 404,
        statusText: "Not Found",
        headers: {},
        data: { error: { code: "not_found", message: "Document not found", details: { id: "x" }, request_id: "abc" } },
      },
    });
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 404, code: "not_found", message: "Document not found", requestId: "abc" });
    expect(err.details).toEqual({ id: "x" });
  });

  it("handles non-envelope HTTP errors", () => {
    const err = normalizeError({ response: { status: 502, statusText: "Bad Gateway", headers: {}, data: "<html>" } });
    expect(err).toMatchObject({ status: 502, code: "http_502", message: "Bad Gateway" });
  });

  it("reports timeouts and network failures distinctly", () => {
    expect(normalizeError({ code: "ECONNABORTED" }).code).toBe("timeout");
    expect(normalizeError(new Error("Network Error")).code).toBe("network_error");
  });
});
