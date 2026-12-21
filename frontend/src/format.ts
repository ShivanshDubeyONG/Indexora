// Formatting for measured values. A value that is not a finite number shows as UNAVAILABLE;
// a real 0 is a measurement and prints as 0, never as a fallback number.

export const UNAVAILABLE = 'Unavailable';

export function isMetric(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

/** Fixed decimals, then the unit: fixed(150.685, 2, ' ms') -> "150.69 ms". */
export function fixed(value: unknown, digits: number, suffix = ''): string {
  return isMetric(value) ? `${value.toFixed(digits)}${suffix}` : UNAVAILABLE;
}

/** A 0..1 fraction as a percentage: percent(0.9507) -> "95.1%". */
export function percent(value: unknown, digits = 1): string {
  return isMetric(value) ? `${(value * 100).toFixed(digits)}%` : UNAVAILABLE;
}

/** Thousands separators, at most maxDigits decimals: grouped(10542) -> "10,542". */
export function grouped(value: unknown, maxDigits = 1): string {
  return isMetric(value) ? value.toLocaleString('en-US', { maximumFractionDigits: maxDigits }) : UNAVAILABLE;
}

export function textOr(value: string | null | undefined): string {
  return value ? value : UNAVAILABLE;
}
