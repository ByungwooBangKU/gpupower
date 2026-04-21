import matplotlib.pyplot as plt
import os
import numpy as np


def plot_power(file_paths):
    """
    Plots power usage over time for each file in file_paths
    :param file_paths: list of file paths to plot
    :return: None
    """

    def get_power_values(file_path):
        """
        Gets power values from file
        :param file_path: path to file
        :return: time_values, power_values
        """
        with open(file_path, "r") as f:
            lines = f.readlines()

        time_values = []
        power_values = []
        measure_time_values = [0]
        for i, line in enumerate(lines):
            # try:
            time_values.append(float(line.split(",")[0]))
            power_values.append(float(line.split(",")[1]))
        # except:
        #     # Cut list to the same size
        #     time_values = time_values[:i]
        #     power_values = power_values[:i]
        #     measure_time_values = measure_time_values[:i]

        # Order list by time
        time_values, power_values = zip(*sorted(zip(time_values, power_values)))

        # Calculate measure time values
        for i, time_value in enumerate(time_values):
            if i == 0:
                continue
            measure_time_values.append(time_value - time_values[i - 1])

        return time_values, np.divide(power_values, 1000), measure_time_values

    # Sort file paths
    file_paths = sorted(file_paths)

    # Plot power usage over time for each file
    _, axis = plt.subplots(figsize=(20, 10))
    # axis2 = plt.twinx()
    for i, file_path in enumerate(file_paths):
        time_values, power_values, measure_time_values = get_power_values(file_path)
        if i > (len(file_paths) / 2) - 1:
            color = "tab:red"
        else:
            color = "tab:blue"
        axis.plot(time_values, power_values, "--", label=file_path, color=color)

    axis.set_xlabel("Time (s)")
    axis.set_ylabel("Power (W)")
    # axis2.set_ylabel("Measure Time (s)")
    # axis2.set_ylim(0, 0.1)
    axis.legend()
    plt.title("Power Usage Over Time")
    plt.savefig("power.png")


if __name__ == "__main__":
    filepaths = [
        "/auto/pdelestrac/WORK/gpu-power-experiments/ubench/power0.log",
        "/auto/pdelestrac/WORK/gpu-power-experiments/ubench/power1.log",
    ]
    plot_power(file_paths=filepaths)
