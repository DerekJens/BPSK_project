import tx
import rx
import channel
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erfc

def main():
    params = {'bit_rate': 800e3,
              'sample_rate': 10e6,
              'CFO': 1e3,
              }

    alpha = 0.35
    span = 16
    num_bits = 1000
    ebno_db_array = np.arange(-6, 11, 1)

    output = {}

    for ebno_db in ebno_db_array:
        print(f"\nRunning Eb/N0: {ebno_db}")
        true_bits, signal = tx.run_transmitter(num_bits,
                                                alpha, 
                                                span, 
                                                params,
                                                plot = False
                                                )

        channel_signal = channel.simulate_channel(signal, 
                                                ebno_db, 
                                                params,
                                                plot = False
                                                )
        
        received_signal, ber = rx.run_receiver(channel_signal,
                                        params,
                                        alpha,
                                        span,
                                        true_bits,
                                        ebno_db,
                                        plot = False
                                        )
        
        output[ebno_db] = ber
    

    # Plotting BER theory and simulated
    ebn0_theory = np.linspace(ebno_db_array.min(), ebno_db_array.max(), 200)

    ber_theory = 0.5 * erfc(np.sqrt(10**(ebn0_theory / 10)))       
    plt.figure()
    plt.semilogy(output.keys(), output.values(), color = 'blue')
    plt.semilogy(ebn0_theory, ber_theory, color = 'red')
    plt.legend(['Simulated', 'Theory'])
    plt.grid()
    plt.xlabel("Eb/N0")
    plt.ylabel("BER")
    plt.show()

    
    return 0

if __name__ == "__main__":
    main()