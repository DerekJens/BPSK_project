# BPSK Modem — Northwood space Take home project

The goal is to implement and understand the underlying DSP algorithms rather than rely on a black-box modem library. NumPy is used for numerical processing, SciPy for selected signal-processing operations, and Matplotlib for visualization.

## System architecture

```mermaid
flowchart TD
 A[Random bits] --> B[BPSK mapping]
 B --> C[Rational upsampling and RRC pulse shaping]
 C --> D[Channel: AWGN and frequency offset]
 D --> E[RRC matched filter]
 E --> F[Coarse Frequency Correctoin]
 F --> G[Amplitude normalization]
 G --> H[Gardner timing recovery]
 H --> I[Costas loop]
 I --> J[Demodulate]
 J --> K[BER evaluation]
```

Files:
`main.py`: Run every file and compare simulated BER to theoretical BER|
`tx.py` : Bit -> BPSK generation, resampling and RRC pulse shaping |
`channel.py`: AWGN and Doppler Frequency offset |
`rx.py`: Carrier and timing recovery, matched filtering, detection and BER |

Separating the steps of transmission, channel simulation, and receiving allows for easy debugging and more readable code.

### Default parameters

Bit rate: 800 kbps
Sample Rate: 10Mhz
Samples per symbol: 12.5
RRC Roll-off: 0.35
RRC Span: 16
Payload Length: 1000
Payload Duration: 100ms
Carrier Frequency Offset: 1khz
Eb/N0 Sweep: -5:10 db 

## 1. Transmitter (`tx.py`)

### `run_transmitter(num_bits, alpha, span, params, plot=True)`

Runs bit/bpsk generation, upsampling and downsampling, RRC filtering, and plots.

### `create_rand_bpsk_source(num_bits, bit_rate, duration=0.1)`

Generates a random bpsk payload using `numpy.random.default_rng()`, repeating it to match to the duration in seconds given a bit rate. Computes `total_bits = int(bit_rate * duration)` and repeats the payload `ceil(total_bits / num_bits)` times using `np.tile`.  The default configuration produces exactly 80,000 bits. Returns `(bits, symbols)`.

### `upsample(signal, up)`

Inserts `up - 1` zeros between input samples. The subsequent RRC pulse shaping filter provides interpolation.


### `downsample(signal, down)`

Retains every `down`-th sample using Python slicing. Use this after pulse shaping due to fractional samples per symbol, otherwise we would lose information on every other bit.

### `rrc_taps(alpha, span, up)`

Constructs an FIR root-raised-cosine impulse response. `alpha` gives us the roll off factor, with a higher roll off giving us faster pulse duration but worse bw efficiency, and vice verse, `span` allows us to control the lenght of the filter, and `up` represents samples per symbol for the filter.


## 2. Channel model (`channel.py`)

### `simulate_channel(signal, EbN0_db, params, plot = True)`

Calls AWGN and Frequency Offset to simulate the channel the signal goes through. Returns the resulting noisy signal. Optional plots show the original, noisy, and frequency-shifted waveforms and the output PSD.

### `AWGN(signal, EBNO_db, fs, symbol_rate, seed=None)`

Adds independent Gaussian noise to both I and Q components.


### `doppler(signal, offset, fs)`

Models a constant carrier frequency mismatch using frequency offset

$$r[n]=s[n]e^{j2\pi\Delta f n/f_s}.$$

## 3. Receiver (`rx.py`)

### `run_receiver(signal, params, alpha, span, true_bits, Eb_N0_db, plot=True)`

Operates the matched filtering, coarse CFO correction, RMS normalization, Gardner timing recovery, Costas frequency recovery, BPSK demodulation and BER evaluation.

We use matched filtering first to maximize SNR in the signal so the AWGN doesn't interfere with the CFO correction.

### `interpolate(signal, t)`

Linear interpolation while fixing fractional sample times. With $i=\lfloor t\rfloor$ and $\mu=t-i$,

$$\hat r(t)=(1-\mu)r[i]+\mu r[i+1].$$

### `coarse_freq_estimation(signal, fs)`

Squares the signal, removing bpsk modulation. Estimates adjacent samples phase differences, and converts that into a frequency offset that is present within the signal. This is then multiplied by the signal and corrects the frequency offset.

### `gardner_timing_recovery(signal, fs, bit_rate, kp=0.01, ki=0.0001, initial_delay=0.0)`

A blind timing error correcting algorithm. Let $x_E$ and $x_L$ be consecutive symbol-center candidates and $x_M$ their midpoint. The 
$$e_k=\Re\{(x_E-x_L)x_M^*\}.$$

A PI loop then with base updates the timing index.

$$I_{k+1}=I_k+k_i e_k,$$
$$t_{k+1}=t_k+S+k_p e_k+I_{k+1}.$$

It uses the early candidate at each sample index for the output and converts the signal into a 1 sample per symbol signal that can then be used to convert to bits.

### `costas_loop(signal, kp=0.01, ki=0.0001)`

This function folowos the architecture:
![Figure 1: Costas Loop](assets/CostasLoop.png)

Tracks residual carrier phase and frequency at the recovered symbol rate. For each symbol, derotate by the current phase estimate:

$$z_k=r_ke^{-j\hat\phi_k}.$$

The second-order loop updates its frequency and phase estimates:

$$\hat\omega_{k+1}=\hat\omega_k+\beta e_k,$$
$$\hat\phi_{k+1}=\hat\phi_k+\hat\omega_{k+1}+\alpha e_k.$$

The function returns the corrected complex symbols. 

### `bpsk_demodulate(signal)`

Returns a numpy array based on the sample's sign. If s > 0 then the bit = 1, if s < 0 then the bit = 0.

### `ber_calculate(received_bits, true_bits, skip=1000)`

Aligns the demodulated bits and true bits before measuring errors. Both bit arrays are converted to BPSK symbols, then scipy's cross-correlation estimates the lag:

$$C[\ell]=\sum_n a_{rx}[n+\ell]a_{tx}[n].$$

The implementation searches only lags within ±1000 symbols and chooses the largest correlation. If the largest correlation is negative, then we invert the signal. Positive lag trims the received sequence; negative lag trims the transmitted sequence. Both are cropped to the minimum length between the two, the first `skip` bits are discarded.

$$\mathrm{BER}=\frac{1}{N}\sum_{k=0}^{N-1}\mathbf{1}[\hat b_k\ne b_k].$$

Returns the scalar BER and prints number of compared bits.

## 4. `main.py`

### `main()`

Defines the default configuration. Calls the transmitter, channel, and receiver. Stores each measured BER in a dictionary keyed by Eb/N0, and plots the simulated and theoretical curves on a logarithmic BER axis.

The sweep simulates once per noise level.

For ideal BPSK in AWGN, the theoretical BER is

$$P_b=Q(\sqrt{2E_b/N_0})=\frac12\operatorname{erfc}(\sqrt{E_b/N_0}).$$

## 5. Made plots

- Original symbols and constellation
- RRC Filter impulse response and psd
- Pulse shaped signal and psd
- Noisy signal and psd
- Signal constellation before and after costas loop
- Signal timing before and after gardner timing
- BER theoretical vs simulated graphs

## 6. Limitations and future work
- Improving coarse frequency estimation at lower Eb/N0s
- Implement loop gain variable functions
- Provide pilots to help with estimation and easier BER calculation
- Parallelizing the separate Eb/N0 simulations for faster processing
- Experimenting varying filter parameters
- Monte Carlo simulations for better Eb/N0 Graphs

## Author

Derek Jensen
