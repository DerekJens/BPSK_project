import numpy as np
import matplotlib.pyplot as plt
from fractions import Fraction
from tx import rrc_taps
import scipy.signal

def run_receiver(signal, params, alpha, span, true_bits, Eb_N0_db, plot = True):

    fs = params['sample_rate']
    bit_rate = params['bit_rate']
    sps = fs/bit_rate

    frac = Fraction(sps).limit_denominator(100)
    num = frac.numerator
    denom = frac.denominator

    #matched filtering
    matched_filter, _ = rrc_taps(alpha, span, sps)
    matched_filter = np.conj(matched_filter[::-1])

    matched_signal = np.convolve(signal, matched_filter, 'full')

    #coarse freq est
    CFO_signal, freq_est = coarse_freq_estimation(matched_signal, fs, int(sps)) 
    print(f"estimated freq offset: {freq_est}")

    #normalize signal
    normalized_signal = CFO_signal / np.sqrt(np.mean(np.abs(CFO_signal) ** 2) + 1e-12)

    #remove filter delay based on length of filter
    tx_filter, _ = rrc_taps(alpha, span, num)

    tx_delay = (len(tx_filter) - 1) / (2 * denom)
    rx_delay = (len(matched_filter) - 1) / 2

    filter_delay = tx_delay + rx_delay

    #gardner timing loop
    timed_signal = gardner_timing_recovery(normalized_signal, fs, bit_rate, initial_delay = filter_delay)

    #fine frequency offset correction
    costas_signal = costas_loop(timed_signal)

    #demodulate from bpsk
    bits = bpsk_demodulate(costas_signal)

    ber = ber_calculate(bits, true_bits)
    #give calculation of ber
    print(f"Eb/N0: {Eb_N0_db}, BER: {ber}")


    if plot:
        fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(10, 8))

        axes[0].scatter(
            timed_signal[1000:].real,
            timed_signal[1000:].imag,
            s=2, alpha=0.2
        )
        axes[0].set_title('Before costas')


        axes[1].scatter(
            costas_signal[1000:].real,
            costas_signal[1000:].imag,
            s=2, alpha=0.2
        )
        axes[1].set_title('After costas')

        axes[2].plot(costas_signal[:1000].real)
        axes[2].plot(costas_signal[:1000].imag)
        axes[2].set_title('recovered symbols')
        plt.tight_layout()
        plt.show(block = False)

        

        # Before Gardner timing recovery
        time = np.linspace(-1, 1, 100)
        n = np.arange(len(normalized_signal))
        fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(10, 8))
        for k in range(1000, 1200):

            center = filter_delay + k * sps
            indices = center + time * sps

            if indices[-1] >= len(normalized_signal):
                break

            trace = np.interp(indices, n, normalized_signal.real)
            
            axes[0].plot(time, trace, color='blue', alpha=0.1)

            axes[0].axvline(0, color='red', linestyle='--')
            axes[0].set_title('Before Gardner Timing Recovery')
            axes[0].set_xlabel('Symbol Periods')
            axes[0].set_ylabel('Amplitude')
            axes[0].grid(True)


            # After Gardner timing recovery
        for k in range(1000, min(1200, len(timed_signal) - 2)):

            axes[1].plot(
                [-1, 0, 1],
                timed_signal[k:k+3].real,
                color='blue', alpha=0.1
            )

            axes[1].axvline(0, color='red', linestyle='--')
            axes[1].set_title('After Gardner Timing Recovery')
            axes[1].set_xlabel('Symbol Periods')
            axes[1].set_ylabel('Amplitude')
            axes[1].grid(True)

            plt.tight_layout()
            plt.show(block=False)

    return costas_signal, ber

def gardner_timing_recovery(signal, fs, bit_rate, kp = 0.01, ki = 0.0001, initial_delay = 0.0):

    #setting initial readings to calculate errors
    sps = fs/bit_rate

    mid_sample = sps/2

    #initial delay used for previous filter delay
    timing = initial_delay

    out = []
    timing_error_integrator = 0.0

    #loop the takes samples at initial timings, uses the gardner error equation, 
    # then shifts the next timings according to error and loop filter parameters
    while timing + sps < len(signal):

        #interpolate needed for fractional sampling woes
        early = interpolate(signal,timing)

        middle = interpolate(signal, timing + mid_sample)

        late = interpolate(signal, timing + sps)

        # Gardner error equation
        error = np.real((early - late) * np.conj(middle))

        # Update timing loop
        timing_error_integrator += ki * error

        #update timing to next symbol while shifting due to error
        timing += (sps+ kp * error + timing_error_integrator)

        #give sample, reducing output to 1sps
        out.append(early)

    return np.array(out)

def interpolate(signal, t):
    """
    Allows us to take the real samples of a fractional sps
    signal, rounding to the most realistic integer sample
    """

    index = int(np.floor(t))
    frac = t - index

    if index < 0 or index + 1 >= len(signal):
        return 0

    return (signal[index] * (1 - frac)
            + signal[index + 1] * frac)

def costas_loop(signal, Kp=0.01, Ki=0.0001):
    """
    BPSK Costas loop.

    Tracks residual carrier frequency and
    phase errors after timing recovery.
    """

    phase = 0
    frequency = 0

    output = []

    for sample in signal:

        #vco Mixer
        corrected = sample * np.exp(-1j * phase)

        #Phase detector
        error = (np.sign(np.real(corrected)) * np.imag(corrected))

        # Update frequency and phase
        frequency += Ki * error

        phase += frequency + Kp * error

        output.append(corrected)

    return np.array(output)
    
def coarse_freq_estimation(signal, fs, lag = 2):
    """
    Raises the signal to the Mth power based on Mth modulation
    to remove modulation.
    Compares the current sample to the previous sample and measures difference in phases.
    Applies that to the frequency estimate and alters the signal to give a better estimate based
    on the offset.
    """

    #raise to Mth power to get remove M-modulation
    signal_squared = signal**2

    #change in phase between a symbol and its previous sample, giving us phase differences
    phase_est = np.angle(np.sum(signal_squared[lag:] * np.conj(signal_squared[:-lag])))

    #convert the phase estimation to a frequency
    freq_estimate = phase_est * fs / (4 * np.pi * lag)

    #apply this estimation to the signal to correct
    n = np.arange(len(signal))
    signal = signal * np.exp(1j * 2 * np.pi * -freq_estimate * n/fs)

    return signal, freq_estimate

def bpsk_demodulate(signal):
    output = np.zeros_like(signal)
    output = (np.real(signal)>0).astype(np.uint8)
    return output

def ber_calculate(received_bits, true_bits, skip=1000):
    """
    Calculating BER From received bits and true bits,
    skipping set bits due to locking of sychronization
    """

    received_bits = np.asarray(received_bits, dtype=float)
    true_bits = np.asarray(true_bits, dtype=float)

    #modulate back to signal to get correct correlation measurements
    received_bits_bpsk = 2 * received_bits - 1
    true_bits_bpsk = 2 * true_bits - 1

    #Cross correlate received and true bits to find start of matching symbols
    corr = scipy.signal.correlate(
        received_bits_bpsk, true_bits_bpsk, mode='full')

    #give indices to find the lag of when the signal would start
    lags = scipy.signal.correlation_lags(len(received_bits), len(true_bits), mode='full')

    #keep valid lags down to one payload length
    valid = np.abs(lags) <= skip
    candidates = np.flatnonzero(valid)

    #best starting idx in the highest correlation vector given
    idx = candidates[np.argmax(np.abs(corr[valid]))]

    lag = lags[idx]
    inverted = corr[idx] < 0

    #aligning starting lag and setting length to match
    if lag >= 0:
        received_bits = received_bits[lag:]
    else:
        true_bits = true_bits[-lag:]

    length = min(len(received_bits), len(true_bits))
    received_bits = received_bits[skip:length]
    true_bits = true_bits[skip:length]

    if len(received_bits) == 0:
        raise ValueError("No bits available for BER")

    if inverted:
        received_bits = 1 - received_bits

    ber = np.mean(received_bits != true_bits)

    print(f"Compared bits: {len(received_bits)}")

    return ber
