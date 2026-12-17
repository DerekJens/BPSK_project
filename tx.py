import numpy as np
import matplotlib.pyplot as plt
from fractions import Fraction

def run_transmitter(
        num_bits, 
        alpha, 
        span, 
        params,
        plot = True):

    fs = params['sample_rate']
    bit_rate = params['bit_rate']
    sps = fs/bit_rate

    frac = Fraction(sps).limit_denominator(100)
    num = frac.numerator
    denom = frac.denominator

    bits, symbols = create_rand_bpsk_source(num_bits, bit_rate)

    rrc_filter, time = rrc_taps(alpha, span, num)

    upsampled = upsample(symbols, num)

    signal = np.convolve(upsampled, rrc_filter, 'full')

    signal = downsample(signal, denom)


    if plot:
        signal_time = np.arange(len(signal))/(fs)
        tx_indices = np.random.randint(0, len(signal), 100)
        symbol_time = np.arange(len(symbols))/bit_rate
        symbol_indicies = np.random.randint(0, len(symbols), 100)

        fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(10, 8))

        axes[0, 0].plot(symbol_time[:100], symbols[:100], color = 'blue')
        axes[0, 0].set_title('First 100 Original Symbols')

        axes[0, 1].scatter(symbols[symbol_indicies].real, 
                           symbols[symbol_indicies].imag, 
                           color = 'blue')
        axes[0, 1].set_title('Original Symbols')
        axes[0, 1].grid()

        axes[1, 0].plot(time, rrc_filter, color = 'red')
        axes[1, 0].set_title(f'RRC Filter alpha = {alpha}')
        axes[1, 0].grid()


        axes[1, 1].psd(rrc_filter, NFFT = 1024, Fs = fs*2)
        axes[1, 1].set_title('RRC PSD')
 
        axes[2, 0].plot(signal_time[len(rrc_filter):len(rrc_filter) + 100], signal[len(rrc_filter):len(rrc_filter) + 100], color = 'purple')
        axes[2, 0].set_title('First 100 pulse shaped signal')
        
        axes[2, 1].psd(signal, NFFT=1024, Fs = fs)
        axes[2, 1].set_title('signal PSD')

        plt.tight_layout()
        plt.show(block = False)

    return bits, signal

def create_rand_bpsk_source(num_bits, bit_rate, duration=0.1):

    rng = np.random.default_rng()
    bits = rng.integers(0, 2, size = num_bits)
    
    #create a repeating payload up to 100 msec
    total_bits= int(bit_rate * duration)
    repeats = int(np.ceil(total_bits/num_bits))

    bits = np.tile(bits, repeats)

    #converting bits to NRZ BPSK symbols [-1, 1]
    symbols = 2 * bits - 1
    print(f"num symbols: {len(symbols)}")
    return bits, symbols

def upsample(signal, up):
    output = np.zeros(len(signal) * up)
    output[::up] = signal
    return output

def downsample(signal, down):
    return signal[::down]

def rrc_taps(alpha, span, up):

    pi = np.pi
     
    if not 0 <= alpha <= 1:
        raise ValueError("Alpha needs to be within [0,1]")
    
    num_taps = int(round(span * up))
    if num_taps % 2 == 0:
        num_taps += 1

    #setting up array for impulse response
    t = (np.arange(num_taps) - (num_taps - 1) / 2) / up
    impulse_response = np.zeros_like(t, dtype=float)

    #creating specific responbse at t = 0
    zero_idx = np.isclose(t, 0.0)
    impulse_response[zero_idx] = 1.0 + alpha*(4/pi - 1)

    #responses at t = 1/4*alpha
    if alpha > 0:
        four_alpha_inv_idx = np.isclose(np.abs(t), 1/(4*alpha))
        impulse_response[four_alpha_inv_idx] = (alpha/np.sqrt(2))\
                                            * ((1 + 2/pi) * np.sin(pi/(4*alpha))\
                                            + (1 - 2/pi) * np.cos(pi/(4*alpha)))
    else:
        four_alpha_inv_idx = np.zeros_like(t, dtype=bool)

    #remaining responses
    remaining_idx = ~(zero_idx | four_alpha_inv_idx)
    t_remaining = t[remaining_idx]
    impulse_response[remaining_idx] = (np.sin(pi * t_remaining * (1 - alpha))\
                                      + (4 * alpha * t_remaining* np.cos(pi * t_remaining * (1 + alpha))))\
                                      /(pi * t_remaining * (1 - (4 * alpha * t_remaining) ** 2))

    #normalizing power
    impulse_response = impulse_response/np.sqrt(np.sum(impulse_response**2))

    return impulse_response, t



