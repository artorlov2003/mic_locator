"""Пример единого конвейера из трёх методов (только независимое использование)."""

import numpy as np

from acoustic_preprocess import (
    FilterChainConfig,
    apply_filter_chain,
    validate_audio,
)

fs = 22050
rng = np.random.default_rng(42)
n = 8192
sample_index = np.arange(n)
source = 0.15 * np.sin(2 * np.pi * 900 * sample_index / fs)
channels = np.tile(source, (4, 1)) + 0.03 * rng.normal(size=(4, n))
noise_reference = 0.03 * rng.normal(size=(4, n))

validation = validate_audio(channels, fs, clip_level=0.999)
if not validation.valid:
    raise ValueError(validation.errors)

# Частоты указаны только для демонстрации API, не как оптимум для БПЛА.
config = FilterChainConfig(low_hz=200.0, high_hz=4000.0)
filtered = apply_filter_chain(channels, noise_reference, fs, config=config)
print("Исходная форма:", channels.shape)
print("Результирующая форма:", filtered.shape)
print("Предупреждения валидации:", validation.warnings)
