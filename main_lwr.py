# -*- coding: utf-8 -*-
import numpy as np
import traffico_macro as tm

Vmax = Umax = 1 #velocita e densita massime

iniz = input('''Scegli il dato iniziale:
0) A scelta
1) u0 = 0.9 se x<0 e 0.1 se x>=0    (cond: free flow)
2) u0 = 0.2 se x<0 e 0.9 se x>=0    (cond: free flow)
3) u0 = 0.0 se x<0 e 1.0 se x>=0    (cond: free flow)
4) u0 = 0.1 se x<0 e 0.4 se x>=0    (cond: free flow)
''')
# 3) u0 = exp(-x^2) (no sol esatta)   (cond: periodiche)
if iniz == '0':
    u0_str = input('Inserisci il dato iniziale in x (es: 0.2*(x<0)+0.3*(x>=0):\n')
    u0 = lambda x: np.array(eval(u0_str))
elif iniz == '1':
    u0 = lambda x: np.array(0.9 * (x < 0) + 0.1 * (x >= 0))
elif iniz == '2':
    u0 = lambda x: np.array(0.2 * (x < 0) + 0.9 * (x >= 0))
elif iniz == '3':
    u0 = lambda x: np.array(0 * (x < 0) + 1 * (x >= 0))
    # u0 = lambda x: np.array(np.exp(- x * x))
elif iniz == '4':
    u0 = lambda x: np.array(0.1 * (x < 0) + 0.4 * (x >= 0))
else:
    ValueError('Dato non trovato!')

try: a = float(input('Scegli l\'estremo sinistro della strada (consigliato: -1): '))
except: a = -1.
try: b = float(input('Scegli l\'estremo destro della strada (consigliato: 1): '))
except: b = 1.

try: T = float(input('Scegli il tempo finale (consigliati: 0.5 per (1, 3, 4)   e   1.5 altrimenti): '))
except: T = 0.5 if iniz in ['1', '3', '4'] else 1.5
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

chiusura = input('''Scegli l'equazione del flusso:
1) Greenshields (con soluzione esatta): f = Vmax*u*(1-u/Umax) 
2) Burger: f = 1/2*u^2
3) Greenberg: f = u*Vmax*ln(Umax/u)
''')

char_rare1_shock2 = 0
if iniz == '1':
    if chiusura == '1':
        char_rare1_shock2 = 1
    elif chiusura == '2':
        char_rare1_shock2 = 2
    elif chiusura == '3':
        char_rare1_shock2 = 1
elif iniz == '2':
    if chiusura == '1':
        char_rare1_shock2 = 2
    elif chiusura == '2':
        char_rare1_shock2 = 1
    elif chiusura == '3':
        char_rare1_shock2 = 2
elif iniz == '3':
    if chiusura == '1':
        char_rare1_shock2 = 2
    elif chiusura == '2':
        char_rare1_shock2 = 1
    elif chiusura == '3':
        char_rare1_shock2 = 2
elif iniz == '4':
    if chiusura == '1':
        char_rare1_shock2 = 2
    elif chiusura == '2':
        char_rare1_shock2 = 1
    elif chiusura == '3':
        char_rare1_shock2 = 2
    

u, movie = tm.lwr(char_rare1_shock2, a, b, T, N, Nt, u0, C, flusso, bordo, Vmax, Umax, chiusura)