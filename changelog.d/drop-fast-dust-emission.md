Removed

- The `fast_dust_emission` option on `WavePrecomp` / the approx policy is gone: it never changed a result (`SEDModel` sets `fast_emission=True` on `DustSEDComponent` and nothing reads it there), so drop it from calls (#4355).
