export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export function isApiError(error: unknown): error is ApiError {
  return error instanceof ApiError;
}

export function describeApiError(error: unknown): string {
  if (isApiError(error)) {
    return error.message;
  }
  return 'Something went wrong. Please try again.';
}
