import numpy as np
import os
from asam_2d import GaussianASAM, SincASAM, CauchyASAM

def main():
    n_rules = 39
    epoch_size = 50
    adapt_iters = epoch_size * 2

    # Load data
    try:
        data = np.loadtxt("2D ASAM/FxnGen2D.dat")
        xin, yin, fxyin = data[:, 0], data[:, 1], data[:, 2]
    except FileNotFoundError:
        print("Error: FxnGen2D.dat not found. Please generate it first.")
        return

    n_points = len(xin)
    n_train = int(0.5 * n_points)

    # Initialize ASAMs
    gsam = GaussianASAM(xin, yin, fxyin, n_rules, n_train, n_points)
    ssam = SincASAM(xin, yin, fxyin, n_rules, n_train, n_points)
    csam = CauchyASAM(xin, yin, fxyin, n_rules, n_train, n_points)

    asams = [gsam, ssam, csam]

    print(f"Epoch Size: {epoch_size}\n")

    # Setup output directories and error log
    output_dir = "2D_output"
    for sam in asams:
        os.makedirs(f"./{output_dir}/{sam.type}", exist_ok=True)

    with open(f"{output_dir}/Errors.dat", "w") as err_file:
        err_file.write("Iter#\t" + "\t".join([sam.type for sam in asams]) + "\n")

        k = 0
        min_err = float('inf')

        while k <= adapt_iters:
            for sam in asams:
                sam.learn()

            if k % epoch_size == 0:
                errors = [sam.approx() for sam in asams]

                # Log errors
                min_err_epoch = min(errors)
                if min_err_epoch < min_err:
                    min_err = min_err_epoch

                err_line = f"{k}"
                for err in errors:
                    err_line += f"\t{err}"
                err_file.write(err_line + "\n")

                loc = asams[np.argmin(errors)].type
                print(f"iter# {k}: Min. Error = {min_err_epoch} using {loc} fit function.")

                # Write epoch data
                for sam in asams:
                    sam.write_epoch(k, output_dir=output_dir)

            k += 1

    print(f"\nDone. Final min MSE = {min_err}")

if __name__ == "__main__":
    main()
