# -*- coding: utf-8 -*-

import numpy as np
import opinione_traffico_folla as otf


'''Modello traffico + Veicolo autonomo per il caso 4'''

#presa input
problema = int(input('''Scegli i dati iniziali:
1) L=1500, N=120, T=1000, v(0)=V(L/N), alfa=1, beta=0, v_i(100)= wV(L/N)
2) L=1500, N=120, T=1000, v(0)=V(L/N), alfa=1, beta=100, v_i(100)= wV(L/N)
3) L=1500, N=90, T=1000, v(0)=V(L/N), alfa=1, beta=0, v_i(100)= wV(L/N)
4) L=1500, N=90, T=1000, v(0)=V(L/N), alfa=1, beta=100, v_i(100)= wV(L/N)  +  Veicolo autonomo\n'''))

if problema not in [0, 1, 2, 3, 4]:
    raise ValueError('Problem not found!')

w = float(input('Scegli w per la nuova velocità maggiore di 0 e minore o uguale a 1: '))
if w < 0 or w > 1:
    raise ValueError('Value out of bounds!')

ordine = int(input('Scegli il metodo numerico da usare: \n1) Eulero esplicito \n2) Heun \n'))
if ordine not in [1, 2]:
    raise ValueError('Method not found!')
    
dt = float(input('Scegli il passo temporale (consigliato minimo 0.1): '))

l = 5 #lunghezza dei veicoli

if problema == 0:
    #caso a scelta
    # L = float(input('Scegli la lunghezza della strada: '))
    # N = int(input('Scegli il numero di macchine: '))
    # T = float(input('Scegli il tempo finale: '))
    # alpha = float(input('Scegli la costante alpha per ovm: '))
    # beta = float(input('Scegli la costante beta per ftl'))
    L, N, T, l = 1500, 120, 1000, 5
    alpha, beta = 0, 100
    dx = L / N # Distanza tra due veicoli, il controllo con la lunghezza è in V
    x0 = np.linspace(0, L - dx, N) # L-dx perché il primo e l'ultimo veicolo coinciderebbero
    # v0 = otf.V(dx, l) * np.ones(N)
    # V0 = lambda x: 0.05*(x<250)+0.5*(x>=250)
    V0 = lambda x: 0 * x
    v0 = V0(x0)
elif problema == 1:
    L, N, T = 1500, 120, 1000
    alpha, beta = 1, 0
    dx = L / N # Distanza tra due veicoli, il controllo con la lunghezza è in V
    x0 = np.linspace(0, L - dx, N) # L-dx perché il primo e l'ultimo veicolo coinciderebbero
    v0 = otf.V(dx, l) * np.ones(N)
elif problema == 2:
    L, N, T = 1500, 120, 1000
    alpha, beta = 1, 100
    dx = L / N # Distanza tra due veicoli, il controllo con la lunghezza è in V
    x0 = np.linspace(0, L - dx, N) # L-dx perché il primo e l'ultimo veicolo coinciderebbero
    v0 = otf.V(dx, l) * np.ones(N)
elif problema == 3:
    L, N, T = 1500, 90, 1000
    alpha, beta = 1, 0
    dx = L / N # Distanza tra due veicoli, il controllo con la lunghezza è in V
    x0 = np.linspace(0, L - dx, N) # L-dx perché il primo e l'ultimo veicolo coinciderebbero
    v0 = otf.V(dx, l) * np.ones(N)
elif problema == 4:
    L, N, T = 1500, 90, 1000
    alpha, beta = 1, 100
    dx = L / N # Distanza tra due veicoli, il controllo con la lunghezza è in V
    x0 = np.linspace(0, L - dx, N) # L-dx perché il primo e l'ultimo veicolo coinciderebbero
    v0 = otf.V(dx, l) * np.ones(N)
else:
    raise ValueError('Problem not found!')

if dx < l: #l=lunghezza veicoli
    raise ValueError('Vehicles are too near to each other')

intVei = False
if problema == 4:
    intVei = input(f'Scegli se avere il veicolo {(N - 1) // 2} intelligente al tempo t=600 (si == 1): ')
    if intVei in ['si', '1']:
        intVei = True

    
x, v, movie = otf.traffic_FTL_OVM_numsol(N, x0, v0, L, alpha, beta, T, dt, ordine, w, intVei, l)
    
    
    
        
