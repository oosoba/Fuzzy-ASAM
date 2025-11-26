import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta
import os

def generate_1d_data():
    """Generates the FxnGen.dat file using a Beta distribution."""
    if not os.path.exists("1D ASAM"):
        os.makedirs("1D ASAM")

    t = np.linspace(0, 1, 1000)

    # FxnGen.dat
    y = beta.pdf(t, 8, 5)
    data = np.column_stack((t, y))
    np.savetxt("1D ASAM/FxnGen.dat", data, fmt='%f\t%f')
    print("Generated 1D ASAM/FxnGen.dat")

def generate_2d_data():
    """Generates the FxnGen2D.dat file using the sin(0.25*x*y) function."""
    if not os.path.exists("2D ASAM"):
        os.makedirs("2D ASAM")

    delta = 19 * (1/99.0)
    x = np.arange(0, 2 * np.pi + delta, delta)
    y = np.arange(0, 2 * np.pi + delta, delta)

    xx, yy = np.meshgrid(x, y)
    z = np.sin(0.25 * xx * yy)

    data = np.column_stack((xx.ravel(), yy.ravel(), z.ravel()))
    np.savetxt("2D ASAM/FxnGen2D.dat", data, fmt='%f\t%f\t%f')
    print("Generated 2D ASAM/FxnGen2D.dat")

def plot_1d_results():
    """
    Plots the results of the 1D ASAM, comparing the original function
    with the best approximation for each model type.
    """
    try:
        original_data = np.loadtxt("1D ASAM/FxnGen.dat")
    except FileNotFoundError:
        print("Original data file not found. Please generate the data first.")
        return

    names = ["Gauss", "Cauchy", "Tanh", "Laplace", "Tri", "Sinc"]
    plt.figure(figsize=(15, 10))

    for i, name in enumerate(names):
        plt.subplot(2, 3, i + 1)

        # Find the latest epoch file
        output_dir = "1D_output"
        epoch_files = [f for f in os.listdir(f"./{output_dir}/{name}") if f.startswith("fuzzyF-")]
        if not epoch_files:
            print(f"No epoch files found for {name}")
            continue

        latest_epoch = max([int(f.split('-')[-1].split('.')[0]) for f in epoch_files])
        approx_data = np.loadtxt(f"./{output_dir}/{name}/fuzzyF-{name}-{latest_epoch}.dat")

        plt.plot(original_data[:, 0], original_data[:, 1], label="Original")
        plt.plot(approx_data[:, 0], approx_data[:, 1], label="Approximation", linestyle='--')
        plt.title(f"Best Approximation using {name} fits")
        plt.legend()

    plt.tight_layout()
    plt.savefig("1d_results.png")
    print("Saved 1D results plot to 1d_results.png")

def plot_2d_results():
    """
    Plots the results of the 2D ASAM, showing the original function and
    the best approximation for each model in a grid.
    """
    try:
        original_data = np.loadtxt("2D ASAM/FxnGen2D.dat")
    except FileNotFoundError:
        print("Original data file not found. Please generate the data first.")
        return

    names = ["Gauss", "Sinc", "Cauchy"]
    fig = plt.figure(figsize=(12, 8))

    # Plot original data
    ax = fig.add_subplot(2, 2, 1, projection='3d')
    ax.plot_trisurf(original_data[:, 0], original_data[:, 1], original_data[:, 2], cmap='viridis')
    ax.set_title("Original Function")

    for i, name in enumerate(names):
        ax = fig.add_subplot(2, 2, i + 2, projection='3d')

        # Find the latest epoch file
        output_dir = "2D_output"
        epoch_files = [f for f in os.listdir(f"./{output_dir}/{name}") if f.startswith("fuzzyF-")]
        if not epoch_files:
            print(f"No epoch files found for {name}")
            continue

        latest_epoch = max([int(f.split('-')[-1].split('.')[0]) for f in epoch_files])
        approx_data = np.loadtxt(f"./{output_dir}/{name}/fuzzyF-{name}-{latest_epoch}.dat")

        ax.plot_trisurf(approx_data[:, 0], approx_data[:, 1], approx_data[:, 2], cmap='viridis')
        ax.set_title(f"Best Approx using {name} fits")

    plt.tight_layout()
    plt.savefig("2d_results.png")
    print("Saved 2D results plot to 2d_results.png")

if __name__ == '__main__':
    # Example usage:
    # 1. Generate the data
    generate_1d_data()
    generate_2d_data()

    # 2. Run the simulations (assuming you run them from the command line)
    # python -m asam_1d.main_1d
    # python -m asam_2d.main_2d

    # 3. Plot the results
    # To plot, you would need to have the output files from the simulations.
    # For now, this script just generates the data.
    # To generate plots, run the main scripts first, then call these functions.
    # e.g. from another script or python console:
    # import plotting
    # plotting.plot_1d_results()
    # plotting.plot_2d_results()
    print("Generating plots...")
    plot_1d_results()
    plot_2d_results()
