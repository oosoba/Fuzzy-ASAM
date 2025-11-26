import numpy as np
import os
from asam_1d import ASAM

def main():
    n_rules = 12
    epoch_size = 200
    adapt_iters = epoch_size * 2

    # Load data
    try:
        data = np.loadtxt("1D ASAM/FxnGen.dat")
        xin, fx = data[:, 0], data[:, 1]
    except FileNotFoundError:
        print("Error: FxnGen.dat not found. Please generate it first.")
        return

    # Initialize ASAM
    asam = ASAM(n_rules=n_rules, n_samples_train=int(0.5 * len(fx)), n_samples_test=len(fx))
    asam.initialize_functions(xin, fx)

    print(f"Number of Testing Points: {asam.n_samples_test}")
    print(f"Number of Training Samples: {asam.n_samples_train}")
    print(f"Number of Rules: {asam.n_rules}")
    print(f"Range of x: {asam.min_x} <--> {asam.max_x}")
    print(f"Epoch Size: {epoch_size}\n")

    # Setup output directories and error log
    output_dir = "1D_output"
    for name in asam.names:
        os.makedirs(f"./{output_dir}/{name}", exist_ok=True)

    with open(f"{output_dir}/Errors.dat", "w") as err_file:
        err_file.write("Iter#\t" + "\t".join(asam.names) + "\n")

        min_err = float('inf')
        loc = ''

        for k in range(adapt_iters):
            asam.learn_all()
            if k % epoch_size == 0:
                errors = asam.approx_all()

                # Log errors
                err_line = f"{k}"
                for name in asam.names:
                    err_line += f"\t{errors[name]}"
                    if errors[name] < min_err:
                        min_err = errors[name]
                        loc = name
                err_file.write(err_line + "\n")

                print(f"iter# {k}: Min. Error = {min_err} using {loc} fit function.")

                # Write epoch data
                for name in asam.names:
                    epoch_filename = f"./{output_dir}/{name}/fuzzyF-{name}-{k}.dat"
                    np.savetxt(epoch_filename, np.column_stack((asam.x_test, asam.approximations[name])), fmt='%f\t%f')

    print("\nDone.")

if __name__ == "__main__":
    main()
