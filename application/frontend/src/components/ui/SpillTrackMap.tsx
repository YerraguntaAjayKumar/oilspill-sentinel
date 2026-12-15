import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import './SpillTrackMap.css';
import { bearing, compass, formatPosition, timestamp, type Conditions, type ForecastPoint, type Position } from './trackingData';

export type { Position } from './trackingData';
export type Boundary = { type: 'Polygon'; coordinates: Position[][] }
  | { type: 'MultiPolygon'; coordinates: Position[][][] };

function hull(points: Position[]) {
  const sorted = points.sort(([a, b], [c, d]) => a - c || b - d);
  const cross = ([a, b]: Position, [c, d]: Position, [e, f]: Position) =>
    (c - a) * (f - b) - (d - b) * (e - a);
  function edge(sequence: Position[]) {
    const result: Position[] = [];
    for (const point of sequence) {
      while (result.length >= 2 && cross(result[result.length - 2], result[result.length - 1], point) <= 0) result.pop();
      result.push(point);
    }
    return result.slice(0, -1);
  }
  return [...edge(sorted), ...edge(sorted.reverse())];
}

const toLatLng = ([lon, lat]: Position): L.LatLngTuple => [lat, lon];

function popup(lines: string[]) {
  const content = document.createElement('div');
  for (const line of lines) {
    const row = document.createElement('p');
    row.textContent = line;
    content.append(row);
  }
  return content;
}

function marker(position: Position, label: string, color: string, layers: L.LayerGroup, permanent = false, details: string[] = []) {
  return L.circleMarker(toLatLng(position), {
    radius: permanent ? 8 : 6, color: '#f8fafc', weight: 2,
    fillColor: color, fillOpacity: 1,
  }).bindTooltip(label, { permanent, direction: 'top', offset: [0, -10], className: 'spill-map-label' })
    .bindPopup(popup([label, formatPosition(position), ...details])).addTo(layers);
}

function arrow(position: Position, direction: number, color: string, layers: L.LayerGroup, size: number, label?: string) {
  const icon = L.divIcon({
    className: 'spill-vector',
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2],
    html: `<span style="display:block;transform:rotate(${direction}deg);color:${color};font-size:${size}px">↑</span>`,
  });
  const arrowMarker = L.marker(toLatLng(position), { icon, interactive: Boolean(label), keyboard: Boolean(label) }).addTo(layers);
  if (label) arrowMarker.bindTooltip(label);
}

export function SpillTrackMap({ boundary, origin, trackPoints, current, selected, playback, observedDetails, currentDetails,
  futureDetails, environment, windGrid, marineGrid }: {
  boundary: Boundary;
  origin: Position;
  trackPoints: ForecastPoint[];
  current?: Position;
  selected?: Position[];
  playback?: Position;
  observedDetails: string[];
  currentDetails: string[];
  futureDetails: string[];
  environment?: Conditions;
  windGrid?: Position;
  marineGrid?: Position;
}) {
  const container = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const overlays = useRef<L.LayerGroup | null>(null);
  const fitted = useRef(false);
  const viewBounds = useRef<L.LatLngBounds | null>(null);
  const [basemap, setBasemap] = useState<'satellite' | 'chart'>('satellite');
  const [showForecast, setShowForecast] = useState(true);
  const [showVectors, setShowVectors] = useState(false);

  useEffect(() => {
    if (!container.current) return;
    const map = L.map(container.current, { zoomControl: false });
    L.control.zoom({ position: 'topright' }).addTo(map);
    L.control.scale({ imperial: false }).addTo(map);
    mapRef.current = map;
    overlays.current = L.layerGroup().addTo(map);
    return () => { map.remove(); mapRef.current = null; overlays.current = null; };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const satellite = basemap === 'satellite';
    const tiles = L.tileLayer(
      satellite
        ? 'https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/BlueMarble_ShadedRelief_Bathymetry/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpeg'
        : 'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
      {
        attribution: satellite ? 'NASA Earth Observatory · Blue Marble via NASA GIBS'
          : '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
        maxZoom: 19,
        maxNativeZoom: satellite ? 8 : 19,
        className: satellite ? 'spill-satellite-tiles' : 'spill-chart-tiles',
      },
    ).addTo(map);
    return () => { tiles.remove(); };
  }, [basemap]);

  useEffect(() => { fitted.current = false; }, [boundary, trackPoints.length]);
  useEffect(() => {
    const map = mapRef.current;
    const layers = overlays.current;
    if (!map || !layers) return;
    layers.clearLayers();
    const scenarios = trackPoints.map((point) => point.positions);
    const path = scenarios.map((positions) => positions[1]);
    const polygons = boundary.type === 'Polygon' ? [boundary.coordinates] : boundary.coordinates;
    const translate = ([lon, lat]: Position, [targetLon, targetLat]: Position): Position => [
      lon + 360 * Math.round((origin[0] - lon) / 360) + targetLon - origin[0],
      lat + targetLat - origin[1],
    ];
    const bounds = L.latLngBounds(path.map(toLatLng));
    if (showForecast && scenarios.length > 1) {
      const corridor = [...scenarios.map((positions) => positions[0]), ...scenarios.slice().reverse().map((positions) => positions[2])];
      const corridorLayer = L.polygon(corridor.map(toLatLng), {
        color: '#60a5fa', fillColor: '#2563eb', fillOpacity: 0.24, weight: 1, opacity: 0.65,
      }).bindTooltip('Windage scenario corridor').addTo(layers);
      bounds.extend(corridorLayer.getBounds());
    }
    for (const polygon of polygons) {
      const observed = L.polygon(polygon.map((ring) => ring.map((point) => toLatLng(translate(point, origin)))), {
        color: '#fbbf24', weight: 3, fillColor: '#f59e0b', fillOpacity: 0.48,
      }).bindTooltip('Satellite-derived candidate').bindPopup(popup(observedDetails)).addTo(layers);
      bounds.extend(observed.getBounds());
    }
    if (showForecast && selected && selected.length === 3) {
      const scenarioPoints = selected.flatMap((position) =>
        polygons.flatMap(([outer]) => outer.map((point) => translate(point, position))));
      const envelope = hull(scenarioPoints);
      if (envelope.length >= 3) {
        const footprintEnvelope = L.polygon(envelope.map(toLatLng), {
          color: '#c4b5fd', fillColor: '#a78bfa', fillOpacity: 0.32, weight: 2, dashArray: '5 4',
        }).bindTooltip('Windage scenario envelope').addTo(layers);
        bounds.extend(footprintEnvelope.getBounds());
      }
      for (const polygon of polygons) {
        L.polygon(polygon.map((ring) => ring.map((point) => toLatLng(translate(point, selected[1])))), {
          color: '#7dd3fc', fillColor: '#38bdf8', fillOpacity: 0.36, weight: 2,
        }).bindTooltip('Estimated footprint at selected time').addTo(layers);
      }
    }
    if (showForecast && path.length > 1) {
      L.polyline(path.map(toLatLng), { color: '#08121f', weight: 9, opacity: 0.85, interactive: false }).addTo(layers);
      L.polyline(path.map(toLatLng), { color: '#7dd3fc', weight: 4, opacity: 1, dashArray: '11 7' }).addTo(layers);
      path.slice(1, -1).forEach((point, index) => {
        if ((index + 1) % 6 === 0) {
          const sample = trackPoints[index + 1];
          const wind = sample.environment?.wind_speed_10m;
          const currentSpeed = sample.environment?.ocean_current_velocity;
          marker(point, timestamp(sample.at), '#0284c7', layers, false, [
            'Model-estimated position', 'Wind · ' + (wind == null ? 'Unavailable' : wind + ' m/s'),
            'Current · ' + (currentSpeed == null ? 'Unavailable' : currentSpeed + ' m/s'),
          ]);
          arrow(point, bearing(point, path[index + 2]), '#a5e7ff', layers, 15);
        }
      });
    }
    if (showForecast && playback) marker(playback, 'Playback position', '#38bdf8', layers);
    if (showForecast && current) marker(current, 'Estimated now', '#22c55e', layers, false, currentDetails);
    marker(origin, 'Satellite boundary', '#f59e0b', layers, true, observedDetails);
    if (showForecast && selected && selected.length === 3) {
      marker(selected[1], 'Selected estimate', '#a855f7', layers, true, futureDetails);
      for (const position of selected) bounds.extend(toLatLng(position));
    }
    if (showVectors && environment) {
      const wind = environment.wind_direction_10m;
      const flow = environment.ocean_current_direction;
      if (windGrid && wind != null && environment.wind_speed_10m != null) {
        arrow(windGrid, (wind + 180) % 360, '#34d399', layers, 29, `Wind from ${compass(wind)} · ${environment.wind_speed_10m} m/s`);
        bounds.extend(toLatLng(windGrid));
      }
      if (marineGrid && flow != null && environment.ocean_current_velocity != null) {
        arrow(marineGrid, flow, '#22d3ee', layers, 23, `Current toward ${compass(flow)} · ${environment.ocean_current_velocity} m/s`);
        bounds.extend(toLatLng(marineGrid));
      }
    }
    viewBounds.current = bounds;
    if (!fitted.current) {
      map.fitBounds(bounds, { padding: [55, 65], maxZoom: 15 });
      fitted.current = true;
    }
  }, [boundary, origin, trackPoints, current, selected, playback, observedDetails, currentDetails,
    futureDetails, environment, windGrid, marineGrid, showForecast, showVectors]);

  return (
    <div className="relative isolate">
      <div ref={container} aria-label="Map of satellite candidate and estimated drift" className="spill-track-map h-[360px] sm:h-[460px] xl:h-[500px]" />
      <div className="absolute left-3 top-3 z-[500] flex max-w-[calc(100%-65px)] flex-wrap gap-1.5">
        {(['satellite', 'chart'] as const).map((layer) => (
          <button key={layer} type="button" aria-pressed={basemap === layer} onClick={() => setBasemap(layer)}
            className={'rounded-full px-3 py-2 text-xs font-semibold ' + (basemap === layer ? 'bg-blue-600 text-white' : 'bg-slate-950/90 text-slate-100')}>
            {layer === 'satellite' ? 'Satellite' : 'Map'}
          </button>
        ))}
        <button type="button" aria-pressed={showForecast} onClick={() => setShowForecast(!showForecast)}
          className={'rounded-full px-3 py-2 text-xs font-semibold ' + (showForecast ? 'bg-blue-950/95 text-sky-200' : 'bg-slate-950/90 text-slate-300')}>
          Prediction
        </button>
        <button type="button" aria-pressed={showVectors} onClick={() => setShowVectors(!showVectors)}
          className={'rounded-full px-3 py-2 text-xs font-semibold ' + (showVectors ? 'bg-emerald-900 text-emerald-100' : 'bg-slate-950/90 text-slate-300')}>
          Wind &amp; current
        </button>
      </div>
      <button type="button" onClick={() => {
        if (viewBounds.current) mapRef.current?.fitBounds(viewBounds.current, { padding: [55, 65], maxZoom: 15 });
      }} className="absolute bottom-9 left-3 z-[500] rounded-md border border-slate-500 bg-slate-950/90 px-3 py-2 text-xs font-medium text-slate-100">
        Fit track
      </button>
    </div>
  );
}
