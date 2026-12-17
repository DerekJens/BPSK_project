import numpy as np
import matplotlib.pyplot as plt


def simulate_channel(signal, 
                     EbN0_db, 
                     params, 
                     plot = True):

    fs = params['sample_rate']
    frequency_offset = params['CFO']
    bit_rate = params['bit_rate']

    gaussian_signal = AWGN(signal, EbN0_db, fs, bit_rate)
    doppled_noisy_signal = doppler(gaussian_signal, frequency_offset, fs)

    if plot:
        signal_length = np.arange(len(signal)) / fs

        fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(10, 8))

        # Plot on individual subplots using [row, col] indexing
        axes[0].plot(signal_length, signal, color = 'blue')
        axes[0].set_title(f"Original signal")

        axes[1].plot(signal_length, gaussian_signal, color="red")
        axes[1].set_title(f"Gaussian signal: {EbN0_db}")

        axes[2].plot(signal_length, doppled_noisy_signal, color="purple")
        axes[2].set_title(f"Doppled signal: {frequency_offset}")

        axes[3].psd(doppled_noisy_signal, NFFT = 1024, Fs = fs)
        axes[3].set_title('Signal psd')

        plt.tight_layout()
        plt.show(block = False)

    return doppled_noisy_signal

def AWGN(signal, EBNO_db, fs, symbol_rate):
    """
    Function to add AWGN noise to a signal based on the EB/N0 in db
    """

    rng = np.random.default_rng() 

    signal_power = np.mean(np.abs(signal) ** 2)

    #db to linear
    ebn0 = 10 ** (EBNO_db / 10.0)

    # snr = eb/n0 * (k/sps)
    # noise variance = p(signal)/snr
    #solving for noise signal in relation to signal
    noise_variance = (signal_power * fs) / (symbol_rate * ebn0)

    #adding noise to real and imaginary part
    noise = np.sqrt(noise_variance / 2) * \
            (rng.standard_normal(signal.shape)\
            + 1j * rng.standard_normal(signal.shape))

    return signal + noise

def doppler(signal, offset, fs):
    """
    Function to add a doppler offset to a signal
    """

    signal_length = np.arange(len(signal))

    #using y[n] = x[n] * e^(j2pi*fd*n/fs)

    doppled_signal = signal \
                     * np.exp(1j * 2 * np.pi * offset * signal_length/fs)
    
    return doppled_signal

