import { useEffect, useState, type FormEvent } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { isAxiosError } from 'axios';
import { Link, useSearchParams } from 'react-router-dom';
import { Activity, CalendarClock, Droplets, Lightbulb, Navigation, Waves, Wind } from 'lucide-react';
import { apiClient } from '../api/client';
import { getAnalysisDetail } from '../api/analysis';
import { listModels } from '../api/models';
import { SpillTrackMap, type Boundary, type Position } from '../components/ui/SpillTrackMap';
import { distanceKm, TrackingAnalytics } from '../components/ui/TrackingAnalytics';
import { atTime, bearing, compass, formatPosition, timestamp, type ForecastPoint } from '../components/ui/trackingData';

type Candidate = {
  analysis_id: string;
  boundary: Boundary;
  centroid: Position;
  area_km2: number;
  area_pixels: number;
  source_filename: string;
  model_id: string;
  threshold: number;
  acquisition_at?: string;
  detected_pixel_percentage?: number;
  region_count?: number;
};

type Forecast = {
  fetched_at: string;
  environment_at: string;
  alert: string | null;
  environment: Record<string, number | null>;
  points: ForecastPoint[];
  wind_grid?: Position;
  marine_grid?: Position;
  coast_source?: string;
  sources?: { endpoint: string; variables: string[]; type: string }[];
};
type Track = Candidate & {
  track_id: string;
  observed_at: string;
  forecast?: Forecast;
  refresh_error?: string | null;
};

function errorMessage(error: unknown) {
  const detail = isAxiosError(error) ? error.response?.data?.detail : undefined;
  return typeof detail === 'string' ? detail : 'Unable to load tracking data. Check the backend connection.';
}

function localInputTime(time: number) {
  const offset = new Date(time).getTimezoneOffset() * 60_000;
  return new Date(time - offset).toISOString().slice(0, 16);
}
const environmentalFields = [
  ['wind_speed_10m', 'Wind speed', 'm/s'],
  ['wind_direction_10m', 'Wind from', '°'],
  ['ocean_current_velocity', 'Surface current', 'm/s'],
  ['ocean_current_direction', 'Current toward', '°'],
  ['wave_height', 'Significant wave height', 'm'],
  ['wave_direction', 'Waves from', '°'],
  ['sea_surface_temperature', 'Sea-surface temperature', '°C'],
];

export function TrackingPage() {
  const [params, setParams] = useSearchParams();
  const [observedAt, setObservedAt] = useState('');
  const [targetAt, setTargetAt] = useState('');
  const [draftTime, setDraftTime] = useState('');
  const [predictionError, setPredictionError] = useState('');
  const [requestedForecast, setRequestedForecast] = useState<Forecast>();
  const [playbackIndex, setPlaybackIndex] = useState<number>();
  const [playing, setPlaying] = useState(false);
  const [now, setNow] = useState(Date.now);
  const trackId = params.get('track');
  const analysis = params.get('analysis');
  const region = params.get('region');
  const candidatePath = '/api/v1/tracking/candidate/' + encodeURIComponent(analysis ?? '') + '/' + encodeURIComponent(region ?? '');
  const detail = useQuery({
    queryKey: ['tracking', trackId, analysis, region],
    enabled: Boolean(trackId || (analysis && region)),
    refetchInterval: trackId ? 30_000 : false,
    queryFn: async () => {
      const path = trackId ? '/api/v1/tracking/' + encodeURIComponent(trackId) : candidatePath;
      return (await apiClient.get<{ data: Candidate | Track }>(path)).data.data;
    },
  });
  const listing = useQuery({
    queryKey: ['tracking', 'list'],
    enabled: !trackId && !analysis,
    queryFn: async () => (await apiClient.get<{ data: Track[] }>('/api/v1/tracking')).data.data,
  });
  const save = useMutation({
    mutationFn: async () => (await apiClient.post<{ data: Track }>(candidatePath, {
      observed_at: observedAt ? new Date(observedAt).toISOString() : undefined,
    })).data.data,
    onSuccess: (track) => setParams({ track: track.track_id }),
  });
  const [demoEnabled, setDemoEnabled] = useState(params.get('demo') === '1');
  const requestForecast = useMutation({
    mutationFn: async (time: number) => (await apiClient.get<{ data: Forecast }>(
      '/api/v1/tracking/' + encodeURIComponent(trackId ?? '') + '/forecast',
      { params: { target_at: new Date(time).toISOString() } },
    )).data.data,
  });
  const demo = useQuery({
    queryKey: ['tracking', 'demo', candidatePath],
    enabled: demoEnabled && !trackId && Boolean(detail.data),
    refetchInterval: 60 * 60_000,
    retry: false,
    queryFn: async () => (await apiClient.get<{ data: Forecast }>(candidatePath + '/demo')).data.data,
  });
  const candidate = detail.data;
  const track = candidate && 'observed_at' in candidate ? candidate : undefined;
  const scene = useQuery({
    queryKey: ['tracking', 'scene', candidate?.analysis_id],
    enabled: Boolean(candidate?.analysis_id),
    queryFn: async () => (await getAnalysisDetail(candidate!.analysis_id)).data,
  });
  const modelList = useQuery({
    queryKey: ['tracking', 'model-benchmarks'],
    enabled: Boolean(candidate),
    queryFn: async () => (await listModels('segmentation')).data,
  });
  const metrics = modelList.data?.find((model) => model.model_id === candidate?.model_id)?.metrics;
  const imagePixels = (scene.data?.image_width ?? 0) * (scene.data?.image_height ?? 0);
  useEffect(() => {
    if (!trackId && !demoEnabled) return;
    const timer = window.setInterval(() => setNow(Date.now()), 30_000);
    return () => window.clearInterval(timer);
  }, [trackId, demoEnabled]);
  const forecast = track ? (
    requestedForecast && (!track.forecast || Date.parse(requestedForecast.fetched_at) >= Date.parse(track.forecast.fetched_at))
      ? requestedForecast : track.forecast
  ) : demo.data;
  const points = forecast?.points ?? [];
  const currentPosition = atTime(points, now)?.positions[1];
  const defaultTime = demoEnabled && !track && points.length ? Date.parse(points[points.length - 1].at) : now;
  const selectedTime = targetAt === 'now' ? now : targetAt ? Date.parse(targetAt) : defaultTime;
  const selected = atTime(points, selectedTime)?.positions;
  const targetIndex = points.findIndex((point) => Date.parse(point.at) >= selectedTime);
  const activeIndex = playbackIndex == null ? undefined : Math.min(playbackIndex, Math.max(0, targetIndex));
  const playbackPoint = activeIndex == null ? undefined : points[activeIndex];
  const playbackTime = playbackPoint ? Math.min(Date.parse(playbackPoint.at), selectedTime) : selectedTime;
  const playbackSample = playbackPoint ? atTime(points, playbackTime) : undefined;
  useEffect(() => {
    if (!playing) return;
    if (activeIndex == null || activeIndex >= targetIndex) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setPlaybackIndex(activeIndex + 1), 180);
    return () => window.clearTimeout(timer);
  }, [playing, activeIndex, targetIndex]);
  useEffect(() => {
    setRequestedForecast(undefined);
    setTargetAt('');
    setDraftTime('');
    setPlaybackIndex(undefined);
    setPlaying(false);
    setPredictionError('');
  }, [trackId, candidatePath]);
  const selectedPoint = selected?.[1];
  const displayedPoints = selected ? [
    ...points.filter((point) => Date.parse(point.at) < selectedTime),
    atTime(points, selectedTime)!,
  ] : points;
  const conditions = playbackSample?.environment ?? forecast?.environment;
  const conditionsAt = playbackSample?.environment_at ?? forecast?.environment_at;
  const coastal = displayedPoints
    .filter((point) => point.coast && Date.parse(point.at) > Date.parse(points[0]?.at))
    .reduce<ForecastPoint | undefined>((closest, point) =>
      !closest || point.coast!.distance_km < closest.coast!.distance_km ? point : closest, undefined);
  const wind = conditions?.wind_speed_10m;
  const waves = conditions?.wave_height;
  const isStale = forecast && now - Date.parse(forecast.fetched_at) > 90 * 60_000;
  const observationTime = track?.observed_at ?? candidate?.acquisition_at;
  const originTime = Date.parse(points[0]?.at ?? observationTime ?? '');
  const futurePathKm = candidate && selectedPoint ? displayedPoints.reduce((sum, point, index) =>
    index ? sum + distanceKm(displayedPoints[index - 1].positions[1], point.positions[1]) : sum, 0) : 0;
  function movement(position: Position, time: number) {
    if (!candidate) return [];
    const distance = distanceKm(candidate.centroid, position);
    const duration = (time - originTime) / 3_600_000;
    const direction = bearing(candidate.centroid, position);
    return [
      timestamp(time),
      'Displacement · ' + distance.toFixed(2) + ' km',
      'Direction · ' + (distance < 0.001 ? 'Stationary' : compass(direction) + ' (' + direction.toFixed(0) + '°)'),
      ...(duration >= 0 ? ['Elapsed · ' + duration.toFixed(1) + ' h'] : []),
      ...(duration > 0 ? ['Mean speed from displacement · ' + (distance / duration / 3.6).toFixed(2) + ' m/s'] : []),
    ];
  }
  async function selectForecast(value: string) {
    const time = value === 'now' ? Date.now() : Date.parse(value);
    setPlaying(false);
    setPlaybackIndex(undefined);
    setPredictionError('');
    if (!Number.isFinite(time) || (Number.isFinite(originTime) && time <= originTime)) {
      setPredictionError('Choose a date and time after the observation or simulated start.');
      return;
    }
    try {
      if (track) setRequestedForecast(await requestForecast.mutateAsync(time));
      else if (!atTime(points, time)) {
        setPredictionError('The selected time is outside available environmental coverage.');
        return;
      }
      if (value === 'now') setNow(time);
      setTargetAt(value);
    } catch (error) {
      setPredictionError(errorMessage(error));
    }
  }
  function startTracking(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    save.mutate();
  }

  return (
    <section className="mx-auto max-w-[1500px] space-y-5">
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-700/70 pb-3">
        <div>
          <h1 className="text-2xl font-semibold text-text-primary">Spill Tracking</h1>
          <p className="mt-1 flex flex-wrap items-center gap-2 text-sm text-text-secondary">
            <span className={demoEnabled && !track ? 'font-medium text-amber-300' : 'text-sky-300'}>
              {demoEnabled && !track ? 'Trajectory demo' : track ? 'Monitoring case' : analysis ? 'Satellite candidate preview' : 'Saved monitoring cases'}
            </span>
            {forecast && <span className="border-l border-slate-600 pl-2">Last refreshed {timestamp(forecast.fetched_at)}</span>}
          </p>
        </div>
        <Link className="rounded-lg border border-border-custom bg-bg-card px-4 py-2 text-sm font-medium text-accent-cyan" to={trackId || analysis ? '/tracking' : '/analysis'}>
          {trackId || analysis ? 'All tracks' : 'Open SAR Analysis'}
        </Link>
      </header>
      {(detail.isLoading || listing.isLoading) && <p role="status">Loading tracking data…</p>}
      {(detail.error || listing.error || save.error) && (
        <p role="alert" className="text-sm text-red-400">{errorMessage(detail.error || listing.error || save.error)}</p>
      )}
      {listing.data && (
        <div className="space-y-2">
          {listing.data.length === 0 && (
            <div className="space-y-3 rounded-xl border border-border-custom bg-bg-card p-6">
              <h2 className="font-semibold">No spills are being tracked</h2>
              <p className="text-sm text-text-secondary">Analyze a georeferenced GeoTIFF and choose a candidate region to create a track.</p>
              <Link to="/analysis" className="inline-block rounded-md bg-cyan-400 px-4 py-2 text-sm font-semibold text-slate-950">Analyze a SAR image</Link>
            </div>
          )}
          {listing.data.map((item) => (
            <Link key={item.track_id} to={'/tracking?track=' + encodeURIComponent(item.track_id)}
              className="flex flex-wrap justify-between gap-2 rounded-lg border border-border-custom bg-bg-card p-4">
              <span className="text-accent-cyan">{item.source_filename}</span>
              <time className="text-sm text-text-secondary">{item.observed_at}</time>
            </Link>
          ))}
        </div>
      )}
      {candidate && (
        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
          {[
            { icon: Droplets, label: 'Satellite candidate area', value: candidate.area_km2.toPrecision(4) + ' km²', color: 'text-amber-300' },
            { icon: Navigation, label: 'Estimated position now', value: currentPosition ? formatPosition(currentPosition) : 'Unavailable', color: 'text-cyan-300' },
            { icon: CalendarClock, label: 'Satellite acquisition', value: track ? timestamp(track.observed_at) : 'Time unverified', color: 'text-violet-300' },
            { icon: Wind, label: 'Wind speed', value: wind == null ? 'Unavailable' : wind + ' m/s', color: 'text-emerald-300' },
            { icon: Waves, label: 'Significant wave height', value: waves == null ? 'Unavailable' : waves + ' m', color: 'text-sky-300' },
          ].map(({ icon: Icon, label, value, color }) => (
            <div key={label} className="flex min-w-0 items-center gap-3 rounded-xl border border-slate-700/70 bg-gradient-to-br from-[#142640] to-[#0f1b2f] p-4">
              <span className={'shrink-0 rounded-full bg-slate-950/40 p-2.5 ' + color}><Icon className="h-5 w-5" /></span>
              <div className="min-w-0">
                <p className="text-xs text-text-secondary">{label}</p>
                <p className="break-words text-sm font-semibold tabular-nums text-text-primary">{value}</p>
              </div>
            </div>
          ))}
        </div>
      )}
      {candidate && (
        <div className="grid min-w-0 gap-3 xl:grid-cols-[minmax(0,1fr)_280px]">
          <div className="min-w-0 space-y-3">
            {demoEnabled && !track && (
              <p className="rounded border border-amber-700 bg-amber-950/40 p-3 text-sm text-amber-200" role="status">
                Trajectory demo · historical boundary with a simulated start time and current model data.
                {forecast?.points[0] && ' Simulated start ' + timestamp(forecast.points[0].at) + '.'}
              </p>
            )}
            <div className="overflow-hidden rounded-xl border border-border-custom bg-bg-card">
              <h2 className="flex items-center gap-2 bg-[#101f34] px-4 py-3 text-sm font-semibold">
                <Activity className="h-4 w-4 text-accent-cyan" /> Spill map
              </h2>
              <SpillTrackMap key={trackId ?? candidatePath} boundary={candidate.boundary} origin={candidate.centroid}
                trackPoints={displayedPoints} current={currentPosition} selected={selectedTime > now ? selected : undefined}
                playback={playbackSample?.positions[1]}
                observedDetails={[
                  candidate.source_filename, observationTime ? timestamp(observationTime) : 'Acquisition time unverified',
                  formatPosition(candidate.centroid), candidate.area_km2.toPrecision(4) + ' km²',
                ]}
                currentDetails={currentPosition ? movement(currentPosition, now) : []}
                futureDetails={selectedPoint ? [...movement(selectedPoint, selectedTime), 'Travel distance · ' + futurePathKm.toFixed(2) + ' km',
                  'Shading shows 1%, 3%, and 5% windage sensitivity.'] : []}
                environment={conditions} windGrid={forecast?.wind_grid} marineGrid={forecast?.marine_grid} />
              <div className="flex flex-wrap gap-x-4 gap-y-2 px-4 py-3 text-xs font-medium">
                <span className="text-amber-300">● Satellite-derived boundary</span>
                {points.length > 0 && <span className="text-sky-300">┄ Estimated path and footprint</span>}
                {currentPosition && <span className="text-green-300">● Estimated position now</span>}
                {selected && selectedTime > now && <span className="text-violet-300">◆ Future estimate and windage envelope</span>}
              </div>
            </div>
            <TrackingAnalytics origin={candidate.centroid} points={displayedPoints} selectedTime={playbackTime} now={now}
              candidatePixels={candidate.area_pixels} imagePixels={imagePixels}
              sceneCoverage={candidate.detected_pixel_percentage ?? scene.data?.predicted_oil_pixel_pct}
              regionCount={candidate.region_count ?? scene.data?.region_count}
              area={candidate.area_km2} observedAt={observationTime} />
            {(track || demoEnabled) && (
              <div className="space-y-3 rounded-xl border border-border-custom bg-bg-card p-4 text-sm">
                <h2 className="flex items-center gap-2 font-semibold"><CalendarClock className="h-4 w-4 text-accent-cyan" /> Forecast timeline</h2>
                {targetIndex > 0 && (
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <button type="button" onClick={() => { setPlaybackIndex(0); setPlaying(true); }} disabled={playing}
                        className="rounded bg-blue-600 px-3 py-1.5 text-xs font-semibold disabled:opacity-50">Play</button>
                      <button type="button" onClick={() => setPlaying(false)} disabled={!playing}
                        className="rounded border border-slate-600 px-3 py-1.5 text-xs font-semibold disabled:opacity-50">Pause</button>
                      <button type="button" onClick={() => { setPlaying(false); setPlaybackIndex(0); }}
                        className="rounded border border-slate-600 px-3 py-1.5 text-xs font-semibold">Reset</button>
                      <span className="text-xs text-sky-200">Playback · {timestamp(playbackTime)}</span>
                    </div>
                    <input aria-label="Forecast timeline" className="w-full accent-cyan-400" type="range"
                      min={0} max={targetIndex} value={activeIndex ?? targetIndex}
                      onChange={(event) => { setPlaying(false); setPlaybackIndex(Number(event.target.value)); }} />
                    <div className="flex justify-between gap-2 text-xs text-text-secondary">
                      <span>{track ? 'Observation' : 'Simulated start'} · {timestamp(points[0].at)}</span>
                      <span>Selected · {timestamp(selectedTime)}</span>
                    </div>
                    {playbackSample && <p className="text-xs text-sky-200">
                      {formatPosition(playbackSample.positions[1])} · {distanceKm(candidate.centroid, playbackSample.positions[1]).toFixed(2)} km displacement
                    </p>}
                  </div>
                )}
                <p className="text-sky-200">{selectedPoint ? 'Estimated position · ' + formatPosition(selectedPoint) + ' · ' + new Date(selectedTime).toLocaleString() : 'Estimate unavailable for the selected time.'}</p>
                {selected && <p className="text-text-secondary">The footprint is translated using the estimated drift. The envelope shows 1%, 3%, and 5% windage scenarios.</p>}
              </div>
            )}
          </div>
          <aside className="flex min-w-0 flex-col gap-2.5">
            <details className="order-5 space-y-3 rounded-xl border border-slate-700/70 bg-[#101f34] p-4">
              <summary className="cursor-pointer text-sm font-semibold">Satellite observation details</summary>
            <div>
              <h2 className="font-semibold text-text-primary">Satellite observation</h2>
              <p className="break-words text-sm text-text-secondary">{candidate.source_filename}</p>
              {observationTime && <time className="text-sm text-text-secondary">{timestamp(observationTime)}</time>}
            </div>
            <dl className="space-y-2 text-sm">
              <dt className="text-text-secondary">Candidate area</dt>
              <dd>{candidate.area_km2.toPrecision(4)} km² · {candidate.area_pixels.toLocaleString()} pixels</dd>
              <dt className="text-text-secondary">Centroid (latitude, longitude)</dt>
              <dd>{candidate.centroid[1].toFixed(5)}°, {candidate.centroid[0].toFixed(5)}°</dd>
              <dt className="text-text-secondary">Segmentation model</dt>
              <dd className="break-all">{candidate.model_id} · threshold {candidate.threshold}</dd>
            </dl>
            {!track && (
              <form onSubmit={startTracking} className="space-y-2">
                <label className="block text-sm text-text-secondary">
                  Satellite acquisition time (local)
                  <input required={!candidate.acquisition_at} type="datetime-local" value={observedAt || (candidate.acquisition_at ? localInputTime(Date.parse(candidate.acquisition_at)) : '')} onChange={(event) => setObservedAt(event.target.value)}
                    className="mt-1 w-full rounded border border-border-custom bg-slate-900 p-2 text-text-primary" />
                </label>
                <button disabled={save.isPending} className="w-full rounded bg-cyan-500 px-3 py-2 text-sm font-semibold text-slate-950 disabled:opacity-50">
                  {save.isPending ? 'Saving…' : 'Save monitoring case'}
                </button>
              </form>
            )}
            </details>
            {!track && (
              <div className="order-6 space-y-2">
                <button type="button" disabled={demo.isFetching} onClick={() => {
                  setNow(Date.now());
                  if (demoEnabled) void demo.refetch();
                  else setDemoEnabled(true);
                }} className="w-full rounded bg-blue-600 px-3 py-2 text-sm font-semibold text-white disabled:opacity-50">
                  {demo.isFetching ? 'Loading live ocean data…' : demoEnabled ? 'Refresh demo trajectory' : 'Show demo with live ocean data'}
                </button>
                {demo.error && <p role="alert" className="text-sm text-red-400">{errorMessage(demo.error)}</p>}
              </div>
            )}
            {(track || demoEnabled) && (
              <>
                <div className="order-1 space-y-2 rounded-xl border border-slate-700/70 bg-[#101f34] p-4 text-sm">
                  <h2 className="flex items-center gap-2 font-semibold"><Activity size={16} className="text-emerald-400" /> Environmental details</h2>
                  {conditionsAt && <p className="text-text-secondary">
                    {Date.parse(conditionsAt) > now ? 'Forecast model fields' : 'Recent model fields'} · {timestamp(conditionsAt)} · <a className="text-accent-cyan underline"
                      href="https://open-meteo.com/" target="_blank" rel="noreferrer">Open-Meteo</a>
                  </p>}
                  <dl className="space-y-2 text-xs">
                    {environmentalFields.map(([key, label, unit]) => {
                      const value = conditions?.[key];
                      return <div key={key} className="flex justify-between gap-2">
                        <dt className="text-text-secondary">{label}</dt>
                        <dd>{value == null ? 'Unavailable' : value.toLocaleString() + ' ' + unit + (unit === '°' ? ' ' + compass(value) : '')}</dd>
                      </div>;
                    })}
                  </dl>
                  {forecast?.sources && <details className="text-xs text-slate-300">
                    <summary className="cursor-pointer">Sources and variables</summary>
                    {forecast.sources.map((source) => <p key={source.endpoint} className="mt-2 break-all">
                      <a href={source.endpoint} className="text-sky-300 underline" target="_blank" rel="noreferrer">{source.type}</a>
                      {' · ' + source.variables.join(', ')}
                    </p>)}
                  </details>}
                </div>
                <div className="order-2 space-y-3 rounded-xl border border-slate-700/70 bg-[#101f34] p-4 text-sm">
                  <h2 className="flex items-center gap-2 font-semibold"><CalendarClock size={16} className="text-cyan-400" /> Prediction controls</h2>
                  <label className="block text-xs text-slate-300">
                    Predict for (local time)
                    <input aria-label="Forecast date" type="date" value={(draftTime || (selectedPoint ? localInputTime(selectedTime) : '')).slice(0, 10)}
                      onChange={(event) => setDraftTime(event.target.value + 'T' + (draftTime.slice(11) || localInputTime(selectedTime).slice(11)))}
                      className="mt-1 block w-full rounded-md border border-slate-600 bg-[#0a182b] p-2 text-sm text-slate-100" />
                  </label>
                  <input aria-label="Forecast time" type="time" value={(draftTime || (selectedPoint ? localInputTime(selectedTime) : '')).slice(11)}
                    onChange={(event) => setDraftTime((draftTime.slice(0, 10) || localInputTime(selectedTime).slice(0, 10)) + 'T' + event.target.value)}
                    className="block w-full rounded-md border border-slate-600 bg-[#0a182b] p-2 text-sm text-slate-100" />
                  <div className="grid grid-cols-2 gap-2">
                    <button type="button" disabled={requestForecast.isPending} onClick={() => void selectForecast('now')}
                      className="rounded-md border border-blue-700 bg-blue-950 px-2 py-2 text-xs font-semibold text-sky-200">Now</button>
                    <button type="button" disabled={requestForecast.isPending}
                      onClick={() => void selectForecast(draftTime || localInputTime(selectedTime))}
                      className="rounded-md bg-blue-600 px-2 py-2 text-xs font-semibold text-white disabled:opacity-50">Forecast</button>
                  </div>
                  {requestForecast.isPending && <p role="status">Checking environmental coverage…</p>}
                  {predictionError && <p role="alert" className="text-amber-300">{predictionError}</p>}
                </div>
                <div className="order-4 space-y-2 rounded-xl border border-slate-700/70 bg-[#101f34] p-4 text-sm" role="status">
                  <h2 className="flex items-center gap-2 font-semibold"><Lightbulb size={16} className="text-amber-400" /> Key insights</h2>
                  {selectedPoint && <p className="text-sky-200">Estimated displacement from the observed boundary centroid · {distanceKm(candidate.centroid, selectedPoint).toFixed(1)} km</p>}
                  <p>Estimated position now · {currentPosition ? formatPosition(currentPosition) : 'Unavailable'}</p>
                  {forecast && <p className="text-text-secondary">Forecast refreshed {timestamp(forecast.fetched_at)}</p>}
                  {!forecast && !track?.refresh_error && !demo.error && <p>Waiting for the first environmental refresh.</p>}
                  {track?.refresh_error && <p className="text-amber-300">{track.refresh_error}</p>}
                  {isStale && <p className="text-amber-300">Forecast is stale.</p>}
                  {forecast?.alert && <p className="text-amber-300">{forecast.alert}</p>}
                </div>
                <div className="order-4 space-y-2 rounded-xl border border-slate-700/70 bg-[#101f34] p-4 text-sm">
                  <h2 className="font-semibold">Coastal proximity</h2>
                  {coastal?.coast ? <>
                    <p>Closest hourly screening point · {coastal.coast.distance_km.toFixed(1)} km from shore</p>
                    <p className="text-xs text-slate-300">{timestamp(coastal.at)} · {formatPosition(coastal.coast.position)}</p>
                    <p className="text-xs text-slate-300">Central scenario at that hour · {coastal.coast.central_distance_km.toFixed(1)} km</p>
                    <p className="text-xs text-slate-300">{forecast?.coast_source}. Screening uses scenario centroids. Coastal arrival and exposure are unassessed.</p>
                  </> : <p className="text-xs text-slate-300">Unavailable for this forecast window.</p>}
                </div>
              </>
            )}
            <div className="order-3 space-y-2 rounded-xl border border-slate-700/70 bg-[#101f34] p-4 text-sm">
              <Link to="/performance" className="flex items-center gap-2 font-semibold text-slate-100 hover:text-sky-300">
                <Activity size={16} className="text-violet-400" /> Model validation
              </Link>
              <dl className="space-y-1 text-xs">
                {([['dice', 'Dice score'], ['iou', 'IoU'], ['precision', 'Precision'], ['recall', 'Recall']] as const).map(([key, label]) => (
                  <div key={key} className="flex justify-between gap-2">
                    <dt className="text-slate-300">{label}</dt>
                    <dd className="tabular-nums text-sky-300">{metrics?.[key]?.toFixed(4) ?? 'Unavailable'}</dd>
                  </div>
                ))}
              </dl>
            </div>
          </aside>
        </div>
      )}
    </section>
  );
}
