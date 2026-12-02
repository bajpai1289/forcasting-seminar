"""Fetch public DWD station 01420 and hourly SMARD German load observations."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from urllib.request import urlopen
import argparse
import json
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def get(url, cache):
    if cache.exists():
        return cache.read_bytes()
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response:
                content = response.read()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(content)
            return content
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def weather(raw, cache):
    sources = []
    for product, folder in [('TU', 'air_temperature'), ('FF', 'wind')]:
        url = f'https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/{folder}/recent/stundenwerte_{product}_01420_akt.zip'
        # Cache key includes fetch date so rerunning on a later day refreshes recent data.
        stamp = pd.Timestamp.now(tz='UTC').strftime('%Y%m%d')
        content = get(url, cache / f'{stamp}_{product}.zip')
        with ZipFile(BytesIO(content)) as archive:
            files = [n for n in archive.namelist() if Path(n).name.startswith('produkt_') and n.endswith('.txt')]
            if len(files) != 1:
                raise ValueError(f'Expected one DWD product in {url}')
            destination = raw / f'produkt_{product.lower()}_recent_01420.txt'
            destination.write_bytes(archive.read(files[0]))
        sources.append(url)
        print('Saved', destination)
    return sources


def energy_series(filter_id, start, end, cache):
    base = f'https://www.smard.de/app/chart_data/{filter_id}/DE'
    index_url = base + '/index_hour.json'
    with urlopen(index_url, timeout=60) as response:
        stamps = json.load(response)['timestamps']
    frames, urls = [], [index_url]
    lower = pd.Timestamp(start, tz='Europe/Berlin').tz_convert('UTC')
    upper = (pd.Timestamp(end, tz='Europe/Berlin') + pd.Timedelta(days=1)).tz_convert('UTC')
    for stamp in sorted(stamps):
        chunk_start = pd.Timestamp(stamp, unit='ms', tz='UTC')
        if chunk_start >= upper or chunk_start + pd.Timedelta(days=8) < lower:
            continue
        url = base + f'/{filter_id}_DE_hour_{stamp}.json'
        # Refresh recent chunks: observed data can be revised.
        key = f'{filter_id}_{stamp}'
        if chunk_start > pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=14):
            key += '_' + pd.Timestamp.now(tz='UTC').strftime('%Y%m%d')
        payload = json.loads(get(url, cache / (key + '.json')))
        frame = pd.DataFrame(payload['series'], columns=['timestamp', str(filter_id)])
        frame['timestamp'] = pd.to_datetime(frame.timestamp, unit='ms', utc=True)
        frame[str(filter_id)] = pd.to_numeric(frame[str(filter_id)], errors='coerce')
        frames.append(frame)
        urls.append(url)
    if not frames:
        raise ValueError(f'No SMARD chunks for {filter_id} in requested period')
    frame = pd.concat(frames).drop_duplicates('timestamp', keep='last').sort_values('timestamp')
    return frame.loc[(frame.timestamp >= lower) & (frame.timestamp < upper)], urls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default='2025-01-01')
    parser.add_argument('--end', default=pd.Timestamp.now(tz='Europe/Berlin').strftime('%Y-%m-%d'))
    args = parser.parse_args()
    if pd.Timestamp(args.start) > pd.Timestamp(args.end):
        parser.error('Start must precede end')
    raw, cache = ROOT/'data'/'raw', ROOT/'data'/'download_cache'
    raw.mkdir(parents=True, exist_ok=True)
    sources = weather(raw, cache)
    load, urls = energy_series(410, args.start, args.end, cache)
    sources += urls
    residual, urls = energy_series(4359, args.start, args.end, cache)
    sources += urls
    frame = load.merge(residual, on='timestamp', how='inner').dropna()
    if frame.empty:
        raise ValueError('No overlapping load and residual-load observations')
    local = frame.timestamp.dt.tz_convert('Europe/Berlin')
    output = pd.DataFrame({'date':local.dt.strftime('%Y-%m-%d'), 'hour':local.dt.hour+1,
                           'load':frame['410']/1000, 'residual_load':frame['4359']/1000})
    # SMARD hourly energy is in MWh; seminar output is GWh.
    if not output.load.median() > 1 or not output.load.median() < 200:
        raise ValueError('Unexpected load scale: confirm SMARD units before using these data')
    output.to_csv(raw/'energy_data_2020_2026.csv', index=False)
    manifest = dict(fetched_at=str(pd.Timestamp.now(tz='UTC')), start=args.start, end=args.end,
                    units='SMARD hourly MWh converted to GWh; DWD temperature Celsius, wind m/s',
                    latest_energy_interval_start=str(frame.timestamp.max()), energy_rows=len(output), sources=sources)
    (raw/'source_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Saved', len(output), 'energy intervals. Latest:', frame.timestamp.max())
    print('NOTE: Current revised observations do not establish historical real-time availability.')


if __name__ == '__main__':
    main()
