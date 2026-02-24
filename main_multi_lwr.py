# -*- coding: utf-8 -*-
import numpy as np
import traffico_macro as tm

Vmax = np.array([1, 0.5]) #velocità massime delle auto e dei camion
Umax = 1 #densità massime delle auto e dei camion
iniz = input('''Scegli il dato iniziale:
0) A scelta
1) u10 = 0.8 se x<0 e 0.2 se x>0 (auto)
   u20 = 0.1 se x<0 e 0.7 se x>0 (camion)
2) u10 = 0.1 se x<0 e 0.7 se x>0 (auto)
   u20 = 0.8 se x<0 e 0.2 se x>0 (camion)
3) u10 = 0.4*exp(-50*(x+0.5)^2) (auto)
   u20 = 0.4*exp(-50*x^2) (camion)
''')
if iniz == '0':
    u10_str = input('Inserisci la densità iniziale in x per le auto (es: 0.2*(x<0)+0.3*(x>=0):\n')
    u20_str = input('Inserisci la densità iniziale in x per i camion (es: 0.2*(x<0)+0.3*(x>=0):\n')
    u10 = lambda x: np.array(eval(u10_str))
    u20 = lambda x: np.array(eval(u20_str))
elif iniz == '1':
    u10 = lambda x: 0.8 * (x < 0) + 0.2 * (x >= 0) #densità iniziale delle auto
    u20 = lambda x: 0.1 * (x < 0) + 0.7 * (x >= 0) #densità iniziale dei camion
elif iniz == '2':
    u10 = lambda x: 0.1 * (x < 0) + 0.7 * (x >= 0) #densità iniziale delle auto
    u20 = lambda x: 0.8 * (x < 0) + 0.2 * (x >= 0) #densità iniziale dei camion
elif iniz == '3':
    u10 = lambda x: 0.4 * np.exp(-50 * (x + 0.5) ** 2) #densità iniziale delle auto
    u20 = lambda x: 0.4 * np.exp(-50 * x ** 2) #densità iniziale dei camion
else:
    ValueError('Dato non trovato!')

u0 = (u10, u20)
a, b = -1, 1

try: T = float(input('Scegli il tempo finale (consigliato: 1.5)'))
except: T = 1.5
try: N = int(input('Scegli il numero di intervalli in cui dividere la strada (consigliato: ~1000): '))
except: N = 1000
try: Nt = int(input('Scegli il numero massimo di iterazioni del metodo (consigliato: grande ~50 000): '))
except: Nt = 50000
try: C = float(input('Scegli la costante C per la condizione FCL tra 0 e 1 (consigliato: 0.45): '))
except: C = 0.45

flusso = input('''Scegli il tipo di flusso: 
1) Lax-Friederichs (o LF)
2) Rusanov (o R)
''')

bordo = input('''Scegli la condizione al bordo:
1) free_flow (o ff)
2) periodiche (o p)
''')

chiusura = '1' # '2' e '3' NON PRONTE
dim = 2 #dimensione del problema

# chiusura = input('''Scegli l'equazione del flusso:
# 1) Greenshields (con soluzione esatta): f = Vmax*u*(1-u/Umax) 
# 2) Burgers: f = 1/2*u^2
# 3) Greenberg: f = Vmax * ln(Umax/u)
# ''')
# s1 = lambda u: u[:len(u)//2]
# s2 = lambda u: u[len(u)//2:]
if chiusura == '1': #chiusura di Greenshields
    f1 = lambda u: Vmax[0] * u[0] * (1 - (u[0] + u[1]) / Umax) #flusso delle auto
    f2 = lambda u: Vmax[1] * u[1] * (1 - (u[0] + u[1]) / Umax) #flusso dei camion
    f = (f1, f2)
    # f = lambda u: np.append(f1(s1(u), s2(u)), f2(s1(u), s2(u))) #flusso totale
    
    lb = lambda s1, s2: Vmax[0]*Umax - s2 + Vmax[1]*Umax - s1
    lc = lambda s1, s2: Vmax[0] * Vmax[1] * s1 * s2
    l1 = lambda u: 1 / (2 * Umax) * (lb(u[0], u[1]) - np.sqrt(lb(u[0], u[1]) ** 2 + 4 * lc(u[0], u[1]))) #autovalori
    l2 = lambda u: 1 / (2 * Umax) * (lb(u[0], u[1]) + np.sqrt(lb(u[0], u[1]) ** 2 + 4 * lc(u[0], u[1])))
    l = (l1, l2)
elif chiusura == '2': #equazione di Burger
    f = lambda u: 1/2 * u * u #flusso
    df = lambda u: u #derivata del flusso
elif chiusura == '3': #chiusura di Greenberg
    f = lambda u: Vmax * np.log(Umax / u) #flusso
    df = lambda u: -Vmax / u #derivata del flusso
else:
    ValueError('Chiusura non trovata!')

u, movie = tm.multi_lwr(a, b, T, N, Nt, u0, C, flusso, bordo, Vmax, Umax, f, l, chiusura, dim)