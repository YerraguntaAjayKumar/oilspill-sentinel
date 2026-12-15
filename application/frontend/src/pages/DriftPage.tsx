import { useState, type FormEvent } from 'react';
import { isAxiosError } from 'axios';
import { apiClient } from '../api/client';

const fields = [
  ['latitude', 'Starting latitude (°)'],
  ['longitude', 'Starting longitude (°)'],
  ['current_east', 'Surface current east (m/s)'],
  ['current_north', 'Surface current north (m/s)'],
  ['wind_east', 'Wind east at 10 m (m/s)'],
  ['wind_north', 'Wind north at 10 m (m/s)'],
  ['windage', 'Windage fraction'],
] as const;

interface DriftResult {
  latitude: number;
  longitude: number;
  target_at: string;
  elapsed_hours: number;
  distance_km: number;
  speed_mps: number;
}

const inputStyle = 'mt-1 w-full rounded-md border border-border-custom bg-bg-card px-3 py-2 text-text-primary';

export function DriftPage() {
  const [useNow, setUseNow] = useState(true);
  const [result, setResult] = useState<DriftResult>();
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setPending(true);
    setError('');
    setResult(undefined);
    try {
      const response = await apiClient.post<{ data: DriftResult }>('/api/v1/drift/estimate', {
        ...Object.fromEntries(fields.map(([name]) => [name, Number(form.get(name))])),
        observed_at: new Date(String(form.get('observed_at'))).toISOString(),
        target_at: (useNow ? new Date() : new Date(String(form.get('target_at')))).toISOString(),
      });
      setResult(response.data.data);
    } catch (err) {
      const detail = isAxiosError(err) ? err.response?.data?.detail : undefined;
      setError(typeof detail === 'string' ? detail : 'Could not estimate drift. Check the inputs and backend connection.');
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="mx-auto max-w-4xl space-y-6">
      <header>
        <h1 className="text-2xl font-semibold text-text-primary">Oil Slick Drift</h1>
        <p className="mt-2 text-sm text-text-secondary">
          Estimate where a selected point on a slick could move over up to 72 hours using constant wind and surface currents.
        </p>
      </header>
      <form onSubmit={submit} className="space-y-5 rounded-lg border border-border-custom bg-bg-card p-5">
        <p className="text-sm text-text-secondary">
          Enter coordinates from the georeferenced scene. Use negative values for westward and southward motion.
        </p>
        <div className="grid gap-4 sm:grid-cols-2">
          {fields.map(([name, label]) => (
            <label key={name} className="text-sm text-text-secondary">
              {label}
              <input className={inputStyle} name={name} type="number" step="any" required
                defaultValue={name === 'windage' ? 0.03 : undefined}
                min={name === 'windage' ? 0 : name === 'latitude' ? -90 : name === 'longitude' ? -180 : undefined}
                max={name === 'windage' ? 1 : name === 'latitude' ? 90 : name === 'longitude' ? 180 : undefined} />
            </label>
          ))}
          <label className="text-sm text-text-secondary">
            Satellite acquisition time (local)
            <input className={inputStyle} name="observed_at" type="datetime-local" required />
          </label>
          <label className="flex items-center gap-2 text-sm text-text-secondary">
            <input type="checkbox" checked={useNow} onChange={(event) => setUseNow(event.target.checked)} />
            Estimate position now
          </label>
          {!useNow && (
            <label className="text-sm text-text-secondary">
              Target time (local)
              <input className={inputStyle} name="target_at" type="datetime-local" required />
            </label>
          )}
        </div>
        <button type="submit" disabled={pending} className="rounded-md bg-cyan-500 px-4 py-2 font-semibold text-slate-950 disabled:opacity-50">
          {pending ? 'Estimating…' : 'Estimate drift'}
        </button>
        {error && <p role="alert" className="text-sm text-red-400">{error}</p>}
      </form>
      {result && (
        <section aria-live="polite" className="space-y-2 rounded-lg border border-border-custom bg-bg-card p-5">
          <h2 className="font-semibold text-text-primary">Estimated position</h2>
          <p className="font-mono text-accent-cyan">{result.latitude.toFixed(5)}°, {result.longitude.toFixed(5)}°</p>
          <p className="text-sm text-text-secondary">
            {new Date(result.target_at).toLocaleString()} · {Math.abs(result.elapsed_hours).toFixed(2)} h
            {result.elapsed_hours < 0 ? ' backward' : ' forward'} · {result.distance_km.toFixed(2)} km · {result.speed_mps.toFixed(2)} m/s
          </p>
          <a className="text-sm text-accent-cyan underline" target="_blank" rel="noreferrer"
            href={`https://www.openstreetmap.org/?mlat=${result.latitude}&mlon=${result.longitude}#map=10/${result.latitude}/${result.longitude}`}>
            View estimated point on map
          </a>
        </section>
      )}
    </section>
  );
}
