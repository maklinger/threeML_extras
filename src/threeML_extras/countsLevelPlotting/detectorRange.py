import numpy as np

def addDetEnergyRangeToPlot(
        ax, h, dlgh, Emin, Emax, name, c="grey", zorder=15):
    h_text = h#*10**(dlgh/2)
    ax.fill_betweenx(
        [h, h * 10 ** dlgh], Emin * np.ones(2), Emax * np.ones(2),
        alpha=1, color=c, zorder=zorder)
    ax.text(
        (Emin*Emax)**0.5, h_text, name,
        ha='center', va='bottom', zorder=zorder+0.5
    )
    return ax
