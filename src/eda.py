from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import periodogram
from statsmodels.tsa.seasonal import STL

from src.data_loader import load_dataset
from src.data_split import split_dataset

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / 'data' / 'processed_timeseries.csv'
OUTPUT_DIR = BASE_DIR / 'results' / 'eda'
SOLAR = 'solar_pv_kw'
LOAD = 'building_load_kw'
TARIFF = 'tariff_inr_kwh'
DT = 1.0


def save_plot(fig, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {filename}')


def daily_energy(df):
    solar = df[SOLAR]
    load = df[LOAD]
    surplus = (solar - load).clip(lower=0)
    deficit = (load - solar).clip(lower=0)
    peak_hours = df.index.hour.isin([18, 19, 20, 21])
    hourly = pd.DataFrame({
        'solar_kwh': solar * DT,
        'load_kwh': load * DT,
        'direct_solar_kwh': np.minimum(solar, load) * DT,
        'surplus_kwh': surplus * DT,
        'peak_net_kwh': deficit.where(peak_hours, 0) * DT,
    })
    daily = hourly.resample('D').sum()
    return daily.loc[hourly.resample('D').size() == 24]


def plot_eda(train, daily):
    week = train.loc[daily.index[0]:].iloc[:168]
    fig, ax = plt.subplots(figsize=(12, 4))
    week[[SOLAR, LOAD]].plot(ax=ax)
    ax.set(title='First complete week: solar and load', ylabel='Power (kW)')
    save_plot(fig, '01_weekly_signals.png')

    hourly = train.groupby(train.index.hour)[[SOLAR, LOAD, TARIFF]].mean()
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    hourly[[SOLAR, LOAD]].plot(ax=axes[0], marker='o')
    axes[0].set(title='Average hourly power', ylabel='Power (kW)')
    axes[1].step(hourly.index, hourly[TARIFF], where='post')
    axes[1].set(ylabel='Tariff (INR/kWh)', xlabel='Hour of day', xticks=range(24))
    save_plot(fig, '02_hourly_profiles.png')

    monthly = daily[['solar_kwh', 'load_kwh', 'surplus_kwh']].resample('MS').mean()
    fig, ax = plt.subplots(figsize=(12, 5))
    monthly.plot.bar(ax=ax)
    ax.set_xticklabels(monthly.index.strftime('%Y-%m'), rotation=45, ha='right')
    ax.set(title='Monthly mean daily energy (complete days)', ylabel='Energy (kWh/day)', xlabel='Month')
    save_plot(fig, '03_monthly_energy.png')

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(daily['surplus_kwh'], bins=25, edgecolor='black')
    ax.axvline(daily['surplus_kwh'].mean(), linestyle='--', label='Mean surplus')
    ax.axvline(daily['surplus_kwh'].quantile(0.90), linestyle=':', label='90th percentile')
    ax.set(title='Daily surplus solar energy', xlabel='Surplus (kWh/day)', ylabel='Number of days')
    ax.legend()
    save_plot(fig, '04_surplus_distribution.png')

    columns = [SOLAR, LOAD, 'ghi_wm2', 'temp_air_c', 'wind_speed_ms']
    corr = train[columns].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    img = ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha='right')
    ax.set_yticks(range(len(columns)), columns)
    for i in range(len(columns)):
        for j in range(len(columns)):
            ax.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center')
    fig.colorbar(img, ax=ax)
    ax.set_title('Pearson correlation: energy and weather')
    save_plot(fig, '05_weather_correlation.png')


def plot_fft(train):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, column in zip(axes, [SOLAR, LOAD]):
        freq, power = periodogram(train[column].to_numpy(), fs=24 / DT,
                                  window='hann', detrend='linear', scaling='spectrum')
        mask = (freq > 0) & (freq <= 6)
        ax.plot(freq[mask], power[mask])
        for f, label in [(1/7, 'Weekly'), (1, '24 h'), (2, '12 h')]:
            ax.axvline(f, linestyle='--', alpha=0.6, label=label)
        ax.set(title=column, ylabel='Power spectrum (kW²)')
        ax.legend()
    axes[-1].set(xlabel='Frequency (cycles/day)', xlim=(0, 6))
    save_plot(fig, '06_fft_spectrum.png')


def plot_stl(train, column, filename):
    fit = STL(train[column], period=24, robust=True).fit()
    components = [train[column], fit.trend, fit.seasonal, fit.resid]
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for ax, series, label in zip(axes, components, ['Original', 'Trend', 'Seasonal', 'Residual']):
        series.iloc[-168:].plot(ax=ax)
        ax.set_ylabel('kW')
        ax.set_title(label)
    fig.suptitle(f'Daily STL decomposition: {column} (last 168 training hours)')
    save_plot(fig, filename)


def print_sizing(daily):
    surplus = daily['surplus_kwh']
    peak = daily['peak_net_kwh']
    usable_fraction = 0.90 - 0.20
    eta_c = eta_d = 0.95
    print('\nBATTERY SIZING — TRAINING DATA ONLY')
    print(f'Complete days: {len(daily)}')
    print(f'Average daily load: {daily.load_kwh.mean():.2f} kWh')
    print(f'Average daily solar: {daily.solar_kwh.mean():.2f} kWh')
    print(f'Mean daily surplus: {surplus.mean():.2f} kWh')
    print(f'90th percentile surplus: {surplus.quantile(0.90):.2f} kWh')
    print(f'Average evening net demand: {peak.mean():.2f} kWh')
    print(f'Mean surplus sizing: {surplus.mean()*eta_c/usable_fraction:.2f} kWh')
    print(f'Evening demand sizing: {peak.mean()/(eta_d*usable_fraction):.2f} kWh')
    print(f'90th percentile surplus sizing: {surplus.quantile(0.90)*eta_c/usable_fraction:.2f} kWh')


def main():
    df = load_dataset(DATA_PATH)
    train, val, test = split_dataset(df)
    for name, part in [('Train', train), ('Validation', val), ('Test', test)]:
        print(f'{name}: {len(part)} rows | {part.index[0]} to {part.index[-1]}')
    daily = daily_energy(train)
    plot_eda(train, daily)
    plot_fft(train)
    plot_stl(train, SOLAR, '07_solar_stl.png')
    plot_stl(train, LOAD, '08_load_stl.png')
    print_sizing(daily)
    print(f'\nGraphs saved in: {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
