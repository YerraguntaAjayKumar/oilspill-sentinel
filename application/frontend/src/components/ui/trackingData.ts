export type Position = [number, number];
export type Conditions = Record<string, number | null>;
export type ForecastPoint = {
  at: string;
  positions: Position[];
  environment_at?: string;
  environment?: Conditions;
  coast?: { distance_km: number; central_distance_km: number; position: Position };
};

const radians = (value: number) => value * Math.PI / 180;

export function bearing([lon, lat]: Position, [nextLon, nextLat]: Position) {
  const delta = radians(nextLon - lon);
  const a = radians(lat), b = radians(nextLat);
  return (Math.atan2(Math.sin(delta) * Math.cos(b),
    Math.cos(a) * Math.sin(b) - Math.sin(a) * Math.cos(b) * Math.cos(delta)) * 180 / Math.PI + 360) % 360;
}

export function compass(degrees: number) {
  return ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.round(degrees / 45) % 8];
}

export function timestamp(value: string | number) {
  return new Date(value).toLocaleString();
}

export function formatPosition([lon, lat]: Position) {
  return lat.toFixed(5) + '°, ' + (((lon + 540) % 360) - 180).toFixed(5) + '°';
}

export function atTime(points: ForecastPoint[], time: number): ForecastPoint | undefined {
  const end = points.findIndex((point) => Date.parse(point.at) >= time);
  if (end < 0 || time < Date.parse(points[0].at)) return undefined;
  const following = points[end];
  if (Date.parse(following.at) === time || end === 0) return following;
  const previous = points[end - 1];
  const fraction = (time - Date.parse(previous.at)) / (Date.parse(following.at) - Date.parse(previous.at));
  return {
    at: new Date(time).toISOString(),
    environment: previous.environment,
    environment_at: previous.environment_at,
    positions: previous.positions.map(([lon, lat], index) => {
      const [nextLon, nextLat] = following.positions[index];
      return [lon + (nextLon - lon) * fraction, lat + (nextLat - lat) * fraction];
    }),
  };
}
