# -*- coding: utf-8 -*-
import mesoscopici as mes
import numpy as np

d = int(input('Scegli la dimensione del problema 1 o 2: '))
if d == 1: f = lambda x, y: 2 * np.sqrt(1 - x**2)
elif d == 2: f = lambda x, y: 3 / 2 * np.sqrt(1 - x**2 - y**2)
else: raise ValueError('La dimensione non è implementata per il metodo dei trapezi')

try: N = int(input('Scegli il numero di punti totali (consigliato: 10000): '))
except: N = 10000
err = input('Scegli se vedere la velocità di convergenza (0==no): ')
sol = np.pi #soluzione esatta

if err in ['0', 'no']:
    Qt, Qmc, Et, Emc = mes.monteCarlo_trapezi(d, f, N, sol)    
    print('L\'errore è: \nT: ', Et, ' \nMC: ', Emc)
else:
    Qt, Qmc = np.zeros(N-4), np.zeros(N-4)
    Et, Emc = np.zeros(N-4), np.zeros(N-4)
    for n in np.arange(4, N):
        Qt[n-4], Qmc[n-4], Et[n-4], Emc[n-4] = mes.monteCarlo_trapezi(d, f, n, sol)
    mes.grafErr(Et, Emc, N-4, d)
    T = np.polyfit(np.log(list(range(4, N))), np.log(Et), 1)[0]
    MC = np.polyfit(np.log(list(range(4, N))), np.log(Emc), 1)[0]
    print('L\'ordine di convergenza è: \nT: ', T, ' \nMC: ', MC)
    print('L\'errore è: \nT: ', Et[-1], ' \nMC: ', Emc[-1])