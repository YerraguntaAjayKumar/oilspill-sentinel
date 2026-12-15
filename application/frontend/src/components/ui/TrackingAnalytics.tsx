import { BarChart3, MapPin } from 'lucide-react';
import { Area, CartesianGrid, ComposedChart, Line, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { atTime, timestamp, type ForecastPoint, type Position } from './trackingData';

export function distanceKm([lon, lat]: Position, [nextLon, nextLat]: Position) {
  const radians = (value: number) => value * Math.PI / 180;
  const a = Math.sin(radians(nextLat - lat) / 2) ** 2
    + Math.cos(radians(lat)) * Math.cos(radians(nextLat)) * Math.sin(radians(nextLon - lon) / 2) ** 2;
  return 12_742.0176 * Math.asin(Math.sqrt(Math.min(a, 1)));
}

const hourLabel = (at: number) => new Date(at).toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit' });

export function TrackingAnalytics({ origin, points, selectedTime, now, candidatePixels, imagePixels, sceneCoverage, regionCount, area, observedAt }: {
  origin: Position;
  points: ForecastPoint[];
  selectedTime: number;
  now: number;
  candidatePixels: number;
  imagePixels?: number;
  sceneCoverage?: number | null;
  regionCount?: number | null;
  area: number;
  observedAt?: string;
}) {
  const coverage = imagePixels && candidatePixels <= imagePixels ? 100 * candidatePixels / imagePixels : undefined;
  const current = atTime(points, now);
  const series = (current && !points.some((point) => Date.parse(point.at) === now)
    ? [...points, current].sort((a, b) => Date.parse(a.at) - Date.parse(b.at)) : points).map((point) => {
    const at = Date.parse(point.at);
    const distances = point.positions.map((position) => distanceKm(origin, position));
    return {
      at,
      estimated: at <= now ? distances[1] : null,
      predicted: at >= now ? distances[1] : null,
      range: [Math.min(...distances), Math.max(...distances)],
    };
  });
  return (
    <div className="grid gap-3 lg:grid-cols-[minmax(210px,1fr)_minmax(0,2fr)]">
      <section className="rounded-xl border border-slate-700/70 bg-[#101f34] p-4">
        <h2 className="mb-4 flex items-center gap-2 text-sm font-semibold"><BarChart3 size={16} className="text-sky-400" /> Spill statistics</h2>
        <div className="flex flex-wrap items-center gap-4">
          <div className="grid h-24 w-24 shrink-0 place-items-center rounded-full p-2.5"
            style={{ background: coverage == null ? '#334155' : `conic-gradient(#fb923c ${coverage}%, #2563eb 0)` }}>
            <div className="grid h-full w-full content-center rounded-full bg-[#101f34] text-center">
              <strong>{coverage == null ? '—' : coverage.toFixed(1) + '%'}</strong>
              <span className="text-[10px] text-slate-300">Scene pixels</span>
            </div>
          </div>
          <dl className="space-y-1 text-xs">
            <dt className="text-orange-300">Selected candidate</dt><dd>{candidatePixels.toLocaleString()} px</dd>
            <dt className="text-blue-300">Total scene pixels</dt><dd>{imagePixels ? imagePixels.toLocaleString() : 'Unavailable'}</dd>
            <dt className="text-slate-300">All segmentation candidates</dt>
            <dd>{sceneCoverage == null ? 'Unavailable' : sceneCoverage.toFixed(2) + '%'} · {regionCount ?? '—'} regions</dd>
            <dt className="text-slate-300">Georeferenced candidate area</dt><dd>{area.toPrecision(4)} km²</dd>
          </dl>
        </div>
        <p className="mt-3 text-xs text-slate-300">{observedAt ? 'Captured ' + timestamp(observedAt) : 'Acquisition time unverified'}</p>
      </section>
      <section className="min-w-0 rounded-xl border border-slate-700/70 bg-[#101f34] p-4">
        <h2 className="flex items-center gap-2 text-sm font-semibold"><MapPin size={16} className="text-sky-400" /> Spill movement forecast</h2>
        {series.length > 1 ? (
          <div className="mt-2 h-36" aria-label="Graph of estimated distance from the satellite boundary centroid">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={series} margin={{ top: 10, right: 10, left: 0, bottom: 4 }}>
                <CartesianGrid stroke="#263b55" vertical={false} />
                <XAxis dataKey="at" type="number" domain={['dataMin', 'dataMax']} tickFormatter={hourLabel} tickCount={4} tick={{ fill: '#b6c5d9', fontSize: 10 }} />
                <YAxis width={45} unit=" km" tick={{ fill: '#b6c5d9', fontSize: 10 }} />
                <Tooltip labelFormatter={(value) => hourLabel(Number(value))} formatter={(value) => Array.isArray(value)
                  ? value.map((item) => Number(item).toFixed(2)).join('–') + ' km' : Number(value).toFixed(2) + ' km'}
                  contentStyle={{ background: '#0b1627', borderColor: '#334155', color: '#f1f5f9' }} />
                {selectedTime >= series[0].at && selectedTime <= series[series.length - 1].at &&
                  <ReferenceLine x={selectedTime} stroke="#fbbf24" strokeDasharray="4 4" />}
                <Area dataKey="range" name="Windage scenario range" stroke="none" fill="#a78bfa" fillOpacity={0.23} isAnimationActive={false} />
                <Line dataKey="estimated" name="Model estimate" stroke="#60a5fa" strokeWidth={2} dot={false} isAnimationActive={false} />
                <Line dataKey="predicted" name="Future forecast" stroke="#c084fc" strokeDasharray="5 4" strokeWidth={2} dot={false} isAnimationActive={false} />
                <ReferenceDot x={series[0].at} y={0} r={4} fill="#fbbf24" />
                {current && <ReferenceDot x={now} y={distanceKm(origin, current.positions[1])} r={4} fill="#22c55e" />}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        ) : <p className="mt-4 text-sm text-slate-300">Forecast unavailable for this case.</p>}
        {series.length > 1 && <p className="text-xs text-slate-300">● <span className="text-amber-300">Start</span> · <span className="text-sky-300">Model estimate</span> · <span className="text-green-300">Now</span> · <span className="text-purple-300">Future and scenario range</span></p>}
      </section>
    </div>
  );
}
