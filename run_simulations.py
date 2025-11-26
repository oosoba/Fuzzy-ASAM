import plotting
import os

def run():
    print("Generating data files...")
    plotting.generate_1d_data()
    plotting.generate_2d_data()
    print("\n" + "="*20)

    print("\nRunning 1D ASAM simulation...")
    ret_1d = os.system("python3 -m asam_1d.main_1d")
    print(f"1D simulation exited with code: {ret_1d}")
    print("\n" + "="*20)

    print("\nRunning 2D ASAM simulation...")
    ret_2d = os.system("python3 -m asam_2d.main_2d")
    print(f"2D simulation exited with code: {ret_2d}")
    print("\n" + "="*20)

    print("\nContents of Gauss directory:")
    os.system("ls -l ./Gauss")
    print("\n" + "="*20)

    print("\nGenerating result plots...")
    plotting.plot_1d_results()
    plotting.plot_2d_results()
    print("\nSimulations and plotting complete.")

if __name__ == "__main__":
    run()
