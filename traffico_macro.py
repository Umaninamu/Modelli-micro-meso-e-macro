# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as anm

'''
perche con laxfriederichs la soluzione è a scala???
+ eulero gas dinamica
'''
def lwr(char_rare1_shock2, a, b, T, N, Nt, u0, C, flusso, bordo, Vmax, Umax, chiusura):
    '''
    Parameters
    ----------
    a : estremo sinistro dell'intervallo spaziale.
    b : estremo destro dell'intervallo spaziale.
    T : tempo massimo.
    N : numero di sottointervalli.
    Nt : numero massimo di iterazioni (grande).
    u0 : densità iniziale.
    C : costante della cfl.
    flusso : tipo del flusso usato 1==lax-friederichs, 2==Rusanov
    bordo : tipo condizioni al bordo 1==free_flow, 2==periodiche
    Vmax : velocità massima
    Umax : densità massima
    chiusura : tipo della chiusura usata 1==Greenshields, 2==Brurgers, 3==Greenberg
    Returns
    -------
    U : densità senza nodi fantasma.
    movie : grafico video, serve solo a farlo partire
    '''
    def s(flusso):
        if flusso in ['LF', 'Lax-Friederichs', '1']:  return np.array([dx / dt for i in range(N + 1)]) #dimensione N+2
        elif flusso in ['R', 'Rusanov', '2']:
            #impilo df scorrendo di una posizione quella sotto, ne faccio il modulo, 
            #prendo il massimo tra la df e la df alla posizione successiva ed escludo l'ultimo elemento
            return np.max(np.abs(np.vstack((df(u[n]), np.roll(df(u[n]), shift = -1)))), axis = 0)[:-1]
        else:   ValueError('Flusso non trovato!')
        
    def condBordo(bordo, u, n):
        if bordo in ['free_flow', 'ff', '1']:
            u[n, 0] = u[n, 1]
            u[n, N + 1] = u[n, N]
        elif bordo in ['periodiche', 'p', '2']:
            u[n, 0] = u[n, N]
            u[n, N + 1] = u[n, 1]
        else:
            ValueError('Condizione al bordo non trovata!')
        return u
    
    def tipoChiusura(chiusura):
        if chiusura == '1': #chiusura di Greenshields
            f = lambda u: Vmax * u * (1 - u / Umax) #flusso
            df = lambda u: Vmax * (-2 * u / Umax + 1) #derivata del flusso
        elif chiusura == '2': #equazione di Burger
            f = lambda u: 1/2 * u * u #flusso
            df = lambda u: u #derivata del flusso
        elif chiusura == '3': #chiusura di Greenberg
            f = lambda u: u * Vmax * np.log(Umax / u) #flusso
            df = lambda u: Vmax * (np.log(Umax / u) - 1) #derivata del flusso
        else:
            f = lambda u: (u**2/(u**2+1/3*(1-u)**2))
            df = lambda u: (2*u*(u**2+1/3*(1-u)**2)) - u**2*(2*u+2/3*u-2/3) / (u**2+1/3*(1-u)**2)**2
        # else:
        #     ValueError('Chiusura non trovata!')
        return f, df
    
    f, df = tipoChiusura(chiusura)

    dx = (b - a) / N #grandezza degli intervalli
    xc = a + (np.arange(0, N + 2) - 1/2) * dx #centri degli intervalli, ovvero gli x_j
    u = np.zeros((Nt + 1, N + 2)) #N+2 per gli intervalli fanstasma
    
    u[0, 1: N+1] = u0(xc[1: N+1])
    u = condBordo(bordo, u, 0)
        
    Dt = [] #salvo tutti i passi temporali anche se servo solo nel video
    n = 0
    t = 0
    Tt = [t] #salvo tutti i tempi anche se serve solo nel video
    while t < T and n < Nt:
        dt = C * dx / np.max(abs(df(u[n, 1: N+1]))) #condizione CFL massima, SE EQUAZIONE SCALARE. ALTRIMENTI si ricalcola ad ogni tempo
        if t + dt > T:
            dt = T - t
            Dt.append(dt)
        else:
            Dt.append(dt)
        #np.convolve con [1,1] è come np.diff ma fa la somma invece della differenza
        F = np.convolve(f(u[n]), [1, 1], mode = 'valid') / 2 - s(flusso) * np.diff(u[n]) / 2 #Dimensione N+1
        u[n + 1, 1: N+1] = u[n, 1: N+1] - dt / dx * np.diff(F) #Dimensione N
        u = condBordo(bordo, u, n+1)
        n += 1
        t = t + dt
        Tt.append(t)
    
    if n < Nt:
        #tolgo le righe in eccesso di u
        u = u[:n+1]
    else:
        print(f'Attenzione! Hai raggiunto il numero massimo di iterazioni Nmax = {Nt}.')
        
    #Soluzioni esatte
    save = 'immagini_video/macro/LWR/lwr.4.7.'
    legenda = ['Sol Approssimata']
    ul = u[0, 0]
    ur = u[0, -1]
    if char_rare1_shock2 == 1 and chiusura != '3': #Le caratteristiche non si intersecano, quindi c'è rarefazione
        legenda += ['Sol Esatta']
        Vs = df(ul)
        Vd = df(ur)
        primo = lambda t, x: u0(x - df(u[0, 1: N+1]) * t) * (x <= Vs * t)
        terzo = lambda t, x: u0(x - df(u[0, 1: N+1]) * t) * (x >= Vd * t)
        if chiusura == '1': #Greenshields
            secondo = lambda t, x: Umax / 2 * (1 - x / (Vmax * t)) * ((x > Vs * t) & (x < Vd * t)) if any((x > Vs * t) & (x < Vd * t)) else 0*x
        elif chiusura == '2': #Burgers
            secondo = lambda t, x: x / t * ((x > Vs * t) & (x < Vd * t)) if any((x > Vs * t) & (x < Vd * t)) else 0*x
        # elif chiusura == '3': #Greenberg
            
        sol = lambda t, x: primo(t, x) + secondo(t, x) + terzo(t, x)
        S = np.array([sol(Tt[i], xc[1: N+1]) for i in range(n + 1)]) # n+1 == len(Tt)
        
        graficoTempo_t(xc[1: N+1], u[-1, 1: N+1], t, a, b, 'Densità', xc[1: N+1], S[-1], legenda, save=save+'0.png') #Grafico al tempo finale
        movie = video(xc[1: N+1], u[:, 1: N+1], Dt, Tt, a, b, n, 'Densità', xc[1: N+1], S, legenda, save=save+'1.mp4')
    elif char_rare1_shock2 == 2: #Le caratteristiche si intersecano, quindi c'è shock
        legenda += ['Sol Esatta']
        if chiusura == '1': #Greenshields
            shock = Vmax * (1 - (ul + ur) / Umax) # Velocità dello shock, per Greenshields
        elif chiusura == '2': #Burgers
            shock = (ul + ur) / 2
        elif chiusura == '3': #Greenberg
            shock = Vmax * (ur * np.log(ur) - ul * np.log(ul) - np.log(Umax) * (ur - ul)) / (ul - ur)
        #Soluzione esatta
        primo = lambda t, x: ul * (x <= shock * t)
        secondo = lambda t, x: ur * (x > shock * t)
        sol = lambda t, x: primo(t, x) + secondo(t, x)
        S = np.array([sol(Tt[i], xc[1: N+1]) for i in range(n + 1)])
            
        graficoTempo_t(xc[1: N+1], u[-1, 1: N+1], t, a, b, 'Densità', xc[1: N+1], S[-1], legenda, save=save+'0.png') #Grafico al tempo finale
        movie = video(xc[1: N+1], u[:, 1: N+1], Dt, Tt, a, b, n, 'Densità', xc[1: N+1], S, legenda, save=save+'1.mp4')
    else:
        graficoTempo_t(xc[1: N+1], u[-1, 1: N+1], t, a, b, 'Densità', save=save+'0.png') #Grafico al tempo finale
        movie = video(xc[1: N+1], u[:, 1: N+1], Dt, Tt, a, b, n, 'Densità', save=save+'1.mp4')
        
    return u[:, 1: N+1], movie #tolgo i nodi fanstasma dalla soluzione


def arz(iniz, a, b, T, N, Nt, u0, v0, C, gamma, flusso, bordo):
    '''
    Parameters
    ----------
    iniz : numero dei dati iniziali, se 1 o 2 c'è soluzione esatta.
    a : estremo sinistro dell'intervallo spaziale.
    b : estremo destro dell'intervallo spaziale.
    T : tempo massimo.
    N : numero di sottointervalli.
    Nt : numero massimo di iterazioni (grande).
    u0 : densità iniziale.
    v0 : velocità iniziale.
    C : costante della cfl.
    flusso: tipo del flusso usato 1==lax-friederichs, 2==Rusanov
    bordo: tipo condizioni al bordo 1==free_flow, 2==periodiche
    Returns
    -------
    U : densità e velocità senza nodi fantasma.
    movie : grafici video per densità e velocità, serve solo a farli partire
    '''

    def s(flusso):
        if flusso in ['LF', 'Lax-Friederichs', '1']:  return np.array([dx / (2 * dt) for i in range(N + 1)]) #dimensione N+2
        elif flusso in ['R', 'Rusanov', '2']:
            # lMax = np.max(np.abs(np.stack([l1(u[n], v[n]), l2(u[n], v[n])], axis=0)), axis=0)
            # return np.max(np.stack([lMax, np.roll(lMax, shift = -1)], axis=0), axis = 0)[:-1]
            l = np.max(np.abs(np.stack([l1(u[n], v[n]), l2(u[n], v[n]), np.roll(l1(u[n], v[n]), shift=-1), np.roll(l2(u[n], v[n]), shift=-1)])), axis=0)[:-1]
            return l
        else:   ValueError('Flusso non trovato!')
    
    def condBordo(bordo, u):
        if bordo in ['free_flow', 'ff', '1']:
            u[0] = u[1]
            u[N + 1] = u[N]
        elif bordo in ['periodiche', 'p', '2']:
            u[0] = u[N]
            u[N + 1] = u[1]
        else:
            ValueError('Condizione al bordo non trovata!')
        return u
    
    Q = lambda u, v: u * (v + p(u))
    
    p = lambda u: u ** gamma #funzione della densità
    dp = lambda u: gamma * u ** (gamma - 1) #derivata della funzione della densità
    ip = lambda u: u ** (1 / gamma) #inversa di p, si usa solo nella soluzione esatta

    # fu = lambda u, v: u * v #flusso
    fu = lambda u, q: q - u * p(u)
    # fv = lambda u, v: u * v * (v + p(u)) #w=v+p(u)
    fq = lambda u, q: q * q / u - q * p(u)
    
    l1 = lambda u, v: v - u * dp(u) #autovalore del jacobiano del flusso
    l2 = lambda u, v: v
    
    dx = (b - a) / N #grandezza degli intervalli
    xc = a + (np.arange(0, N + 2) - 1/2) * dx #centri degli intervalli, ovvero gli x_j
    u = np.zeros((Nt + 1, N + 2)) #N+2 per gli intervalli fanstasma
    v = np.zeros((Nt + 1, N + 2)) #N+2 per gli intervalli fanstasma
    
    u[0, 1: N+1] = u0(xc[1: N+1])
    v[0, 1: N+1] = v0(xc[1: N+1])
    u[0] = condBordo(bordo, u[0])
    v[0] = condBordo(bordo, v[0])
    q = Q(u[0], v[0]) #Calcolo q a partire dai dati iniziali
    
    Dt = [] #salvo tutti i passi temporali anche se servo solo nel video
    n = 0
    t = C * dx / np.max(np.abs([l1(u[0, 1:N+1], v[0, 1:N+1]), l2(u[0, 1:N+1], v[0, 1:N+1])])) #condizione CFL tempo 0
    # t = 0
    Tt = [t] #salvo tutti i tempi anche se serve solo nel video
    while t < T and n < Nt:
        dt = C * dx / np.max(np.abs([l1(u[n, 1:N+1], v[n, 1:N+1]), l2(u[n, 1:N+1], v[n, 1:N+1])])) #condizione CFL massima
        if t + dt > T:
            dt = T - t
            Dt.append(dt)
        else:
            Dt.append(dt)
        #np.convolve con [1,1] è come np.diff ma fa la somma invece della differenza
        Fu = np.convolve(fu(u[n], q), [1, 1], mode = 'valid') / 2 - s(flusso) * np.diff(u[n]) / 2 #Dimensione N+1, SERVE IL SECONDO /2???
        # Fv = np.convolve(fv(u[n], v[n]), [1, 1], mode = 'valid') / 2 - s(flusso) * np.diff(v[n]) / 2 #Dimensione N+1
        Fq = np.convolve(fq(u[n], q), [1, 1], mode = 'valid') / 2 - s(flusso) * np.diff(q) / 2 #Dimensione N+1
        u[n + 1, 1: N+1] = u[n, 1: N+1] - dt / dx * np.diff(Fu) #Dimensione N
        q[1: N+1] = q[1: N+1] - dt / dx * np.diff(Fq) #Dimensione N
        # v[n + 1, 1: N+1] = v[n, 1: N+1] - dt / dx * np.diff(Fv) #Dimensione N
        u[n + 1] = condBordo(bordo, u[n + 1])
        # v[n+1] = condBordo(bordo, v[n+1])
        q = condBordo(bordo, q)
        v[n + 1] = q / u[n + 1] - p(u[n + 1]) #Calcolo v a partire da q
        n += 1
        t = t + dt
        Tt.append(t)
        
    if n < Nt:
        #tolgo le righe in eccesso di u
        u = u[:n+1]
        v = v[:n+1]
    else:
        print(f'Attenzione! Hai raggiunto il numero massimo di iterazioni Nmax = {Nt}.')
    
    #Soluzioni esatte
    save = 'immagini_video/macro/ARZ/arz.5.1.'
    legenda = ['Sol Approssimata']
    rho = ip(v[0, 0] - v[0, -1] + p(u[0, 0])) #stato intermedio
    S = (u[0, 0] * v[0, 0] - rho * v[0, -1]) / (u[0, 0] - rho) #velocità dello shock
    if iniz == '1':
        legenda += ['Sol Esatta']
        #Soluzione esatta Densità
        primo = lambda t, x: u[0, 0] * (x <= l1(u[0, 0], v[0, 0]) * t)
        secondo = lambda t, x: ip((v[0, 0] - x / t + p(u[0, 0])) / (1 + gamma)) * ((l1(u[0, 0], v[0, 0]) * t < x) & (x <= l1(rho, v[0, -1]) * t))
        terzo = lambda t, x: rho * ((l1(rho, v[0, -1]) * t < x) & (x < v[0, -1] * t))
        quarto = lambda t, x: u[0, -1] * (x >= v[0, -1] * t)
        solU = lambda t, x: primo(t, x) + secondo(t, x) + terzo(t, x) + quarto(t, x)
        SU = np.array([solU(Tt[i], xc[1: N+1]) for i in range(n + 1)]) # n+1 == len(Tt)
        #Soluzione esatta Velocità
        primo = lambda t, x: v[0, 0] * (x <= l1(u[0, 0], v[0, 0]) * t)
        secondo = lambda t, x: gamma * ((v[0, 0] + x / t + p(u[0, 0])) / (1 + gamma)) * ((l1(u[0, 0], v[0, 0]) * t < x) & (x < l1(rho, v[0, -1]) * t))
        terzo = lambda t, x: v[0, -1] * (x >= l1(rho, v[0, -1]) * t)
        solV = lambda t, x: primo(t, x) + secondo(t, x) + terzo(t, x)
        SV = np.array([solV(Tt[i], xc[1: N+1]) for i in range(n + 1)])
        
        #Grafici
        graficoTempo_t(xc[1: N+1], u[-1, 1: N+1], t, a, b, 'Densità', xc[1: N+1], SU[-1], legenda, save+'0.png') #Grafico al tempo finale
        graficoTempo_t(xc[1: N+1], v[-1, 1: N+1], t, a, b, 'Velocità', xc[1: N+1], SV[-1], legenda, save+'1.png') #Grafico al tempo finale
        movieu = video(xc[1: N+1], u[:, 1: N+1], Dt, Tt, a, b, n, 'Densità', xc[1: N+1], SU, legenda, save+'2.mp4')
        moviev = video(xc[1: N+1], v[:, 1: N+1], Dt, Tt, a, b, n, 'Velocità', xc[1: N+1], SV, legenda, save+'3.mp4')
    elif iniz == '2':
        legenda += ['Sol Esatta']
        #Soluzione esatta Densità
        primo = lambda t, x: u[0, 0] * (x <= S * t)
        secondo = lambda t, x: rho * ((S * t < x) & (x < v[0, -1] * t))
        terzo = lambda t, x: u[0, -1] * (x >= v[0, -1] * t)
        solU = lambda t, x: primo(t, x) + secondo(t, x) + terzo(t, x)
        SU = np.array([solU(Tt[i], xc[1: N+1]) for i in range(n + 1)])
        #Soluzione esatta Velocità
        primo = lambda t, x: v[0, 0] * (x <= S * t)
        secondo = lambda t, x: v[0, -1] * (x > S * t)
        solV = lambda t, x: primo(t, x) + secondo(t, x)
        SV = np.array([solV(Tt[i], xc[1: N+1]) for i in range(n + 1)])
        
        #Grafici
        graficoTempo_t(xc[1: N+1], u[-1, 1: N+1], t, a, b, 'Densità', xc[1: N+1], SU[-1], legenda, save+'0.png') #Grafico al tempo finale
        graficoTempo_t(xc[1: N+1], v[-1, 1: N+1], t, a, b, 'Velocità', xc[1: N+1], SV[-1], legenda, save+'1.png') #Grafico al tempo finale
        movieu = video(xc[1: N+1], u[:, 1: N+1], Dt, Tt, a, b, n, 'Densità', xc[1: N+1], SU, legenda, save+'2.mp4')
        moviev = video(xc[1: N+1], v[:, 1: N+1], Dt, Tt, a, b, n, 'Velocità', xc[1: N+1], SV, legenda, save+'3.mp4')
    else:
        #Grafici
        graficoTempo_t(xc[1: N+1], u[-1, 1: N+1], t, a, b, 'Densità', save='') #Grafico al tempo finale
        graficoTempo_t(xc[1: N+1], v[-1, 1: N+1], t, a, b, 'Velocità', save='') #Grafico al tempo finale
        movieu = video(xc[1: N+1], u[:, 1: N+1], Dt, Tt, a, b, n, 'Densità', save='')
        moviev = video(xc[1: N+1], v[:, 1: N+1], Dt, Tt, a, b, n, 'Velocità', save='')
    
    return (u[:, 1: N+1], v[:, 1: N+1]), (movieu, moviev) #tolgo i nodi fanstasma dalla soluzione



def arz_ftl(a, b, T, N, Nt, u0, v0, C, gamma, flusso, bordo, Nc, X0, V0, beta, dT, ordine, l):
    '''
    Parameters
    ----------
    ARZ
    a : estremo sinistro dell'intervallo spaziale.
    b : estremo destro dell'intervallo spaziale.
    T : tempo massimo.
    N : numero di sottointervalli.
    Nt : numero massimo di iterazioni (grande).
    u0 : densità iniziale.
    v0 : velocità iniziale.
    C : costante della cfl.
    flusso: tipo del flusso usato 1==lax-friederichs, 2==Rusanov
    bordo: tipo condizioni al bordo 1==free_flow, 2==periodiche
    
    FTL
    Nc : numero di veicoli
    X0 : posizioni iniziali in [a, b]
    V0 : velocita iniziali dei veicoli
    beta : coefficiente di ftl
    dt : passo temporale
    ordine : ordine del metodo, 1=eulero, 2=heun
    l : lunghezza dei veicoli
    Returns
    -------
    U : densità e velocità senza nodi fantasma.
    movie : grafici video per densità e velocità, serve solo a farli partire
    '''
    
    
    
    '''ARZ'''
    def s(flusso):
        if flusso in ['LF', 'Lax-Friederichs', '1']:  return np.array([dx / (2 * dt) for i in range(N + 1)]) #dimensione N+2
        elif flusso in ['R', 'Rusanov', '2']:
            # lMax = np.max(np.abs(np.stack([l1(u[n], v[n]), l2(u[n], v[n])], axis=0)), axis=0)
            l = np.max(np.abs(np.stack([l1(u[n], v[n]), l2(u[n], v[n]), np.roll(l1(u[n], v[n]), shift=-1), np.roll(l2(u[n], v[n]), shift=-1)])), axis=0)[:-1]
            return l
        else:   ValueError('Flusso non trovato!')
    
    def condBordo(bordo, u):
        if bordo in ['free_flow', 'ff', '1']:
            u[0] = u[1]
            u[N + 1] = u[N]
        elif bordo in ['periodiche', 'p', '2']:
            u[0] = u[N]
            u[N + 1] = u[1]
        else:
            ValueError('Condizione al bordo non trovata!')
        return u
    
    Q = lambda u, v: u * (v + p(u))
    
    p = lambda u: u ** gamma #funzione della densità
    dp = lambda u: gamma * u ** (gamma - 1) #derivata della funzione della densità

    # fu = lambda u, v: u * v #flusso
    fu = lambda u, q: q - u * p(u)
    fq = lambda u, q: q * q / u - q * p(u)
    
    l1 = lambda u, v: v - u * dp(u) #autovalore del jacobiano del flusso
    l2 = lambda u, v: v
    
    dx = (b - a) / N #grandezza degli intervalli
    xc = a + (np.arange(0, N + 2) - 1/2) * dx #centri degli intervalli, ovvero gli x_j
    u = np.zeros((Nt + 1, N + 2)) #N+2 per gli intervalli fanstasma
    v = np.zeros((Nt + 1, N + 2)) #N+2 per gli intervalli fanstasma
    
    u[0, 1: N+1] = u0(xc[1: N+1])
    v[0, 1: N+1] = v0(xc[1: N+1])
    u[0] = condBordo(bordo, u[0])
    v[0] = condBordo(bordo, v[0])
    q = Q(u[0], v[0]) #Calcolo q a partire dai dati iniziali
    
    Dt = [] #salvo tutti i passi temporali anche se serve solo nel video
    n = 0
    t = C * dx / np.max(np.abs([l1(u[0, 1:N+1], v[0, 1:N+1]), l2(u[0, 1:N+1], v[0, 1:N+1])])) #condizione CFL tempo 0
    # t = 0
    Tt = [t] #salvo tutti i tempi anche se serve solo nel video
    while t < T and n < Nt:
        dt = C * dx / np.max(np.abs([l1(u[n, 1:N+1], v[n, 1:N+1]), l2(u[n, 1:N+1], v[n, 1:N+1])])) #condizione CFL massima
        if t + dt > T:
            dt = T - t
            Dt.append(dt)
        else:
            Dt.append(dt)
        #np.convolve con [1,1] è come np.diff ma fa la somma invece della differenza
        Fu = np.convolve(fu(u[n], q), [1, 1], mode = 'valid') / 2 - s(flusso) * np.diff(u[n]) / 2 #Dimensione N+1, SERVE IL SECONDO /2???
        Fq = np.convolve(fq(u[n], q), [1, 1], mode = 'valid') / 2 - s(flusso) * np.diff(q) / 2 #Dimensione N+1
        u[n + 1, 1: N+1] = u[n, 1: N+1] - dt / dx * np.diff(Fu) #Dimensione N
        q[1: N+1] = q[1: N+1] - dt / dx * np.diff(Fq) #Dimensione N
        u[n + 1] = condBordo(bordo, u[n + 1])
        q = condBordo(bordo, q)
        v[n + 1] = q / u[n + 1] - p(u[n + 1]) #Calcolo v a partire da q
        n += 1
        t = t + dt
        Tt.append(t)
        
    if n < Nt:
        #tolgo le righe in eccesso di u
        u = u[:n+1]
        v = v[:n+1]
    else:
        print(f'Attenzione! Hai raggiunto il numero massimo di iterazioni Nmax = {Nt}.')
    
    
    
    '''FTL'''
    Nt = int(T / dT) # Numero di intervalli temporali
    dT = T / Nt # Ricalcolo il passo temporale
    X = np.empty((Nt + 1, Nc + 1)) #N+1 perché considero un veicolo fantasma per la condizione free-flow
    V = np.empty((Nt + 1, Nc + 1))
    X[0] = np.append(X0, 2 * X0[-1] - X0[-2]) #aggiungo il veicolo fantasma alla stessa distanza che c'è tra il primo e il secondo
    V[0] = np.append(V0, V0[-1]) #pongo la velocità del veicolo fantasma uguale a quella del primo veicolo
    fX = fV = np.empty(Nc)
    XX = np.empty((Nt + 1, Nc)) #matrice delle distanze
    for n in range(Nt):
        dX = np.diff(X[n]) #vettore delle distanze al tempo n
        dV = np.diff(V[n]) #vettore delle velocità relative al tempo n
        XX[n] = dX #distanze
        #X' = V vettore
        fX = V[n]
        #V' = f vettore
        fV = beta * dV / (dX ** 2)
        
        #Fa sempre Eulero perché serve per heun
        #Eulero esplicito
        X[n + 1] = X[n] + dT * fX
        V[n + 1, :-1] = V[n, :-1] + dT * fV #la velocità del veicolo fantasma è uguale a quella del primo veicolo
        V[n + 1, -1] = V[n + 1, -2] #velocità del veicolo fantasma
        if ordine == 2:
            #Calcolo le distanze al tempo successivo con eulero
            DX = np.diff(X[n + 1])#vettore delle distanze al tempo n
            DV = np.diff(V[n + 1])#vettore delle velocità relative al tempo n
            #Calcolo f al tempo successivo con eulero
            FX = V[n + 1]
            FV = beta * DV / (DX ** 2)
            #Heun
            X[n + 1] = X[n] + dT / 2 * (fX + FX)
            V[n + 1, :-1] = V[n, :-1] + dT / 2 * (fV + FV) #la velocità del veicolo fantasma è uguale a quella del primo veicolo
            V[n + 1, -1] = V[n + 1, -2] #velocità del veicolo fantasma
    XX[Nt] = dX #distanze al tempo finale
    
    #Grafici
    legenda = ['arz', 'ftl']
    graficoTempo_t(xc[1: N+1], u[-1, 1: N+1], t, a, b, 'Densità', X[-1,:-1], l/XX[-1], legenda) #Grafico al tempo finale
    graficoTempo_t(xc[1: N+1], v[-1, 1: N+1], t, a, b, 'Velocità', X[-1,:-1], V[-1, :-1], legenda) #Grafico al tempo finale, V[:N+1] perché escludo il veicolo fantasma

    return (u, v), (X, V)

def multi_lwr(a, b, T, N, Nt, u0, C, flusso, bordo, Vmax, Umax, f, l, chiusura, dim):
    '''
    Parameters
    ----------
    a : estremo sinistro dell'intervallo spaziale.
    b : estremo destro dell'intervallo spaziale.
    T : tempo massimo.
    N : numero di sottointervalli.
    Nt : numero massimo di iterazioni (grande).
    u0 : densità iniziali.
    C : costante della cfl.
    flusso : tipo del flusso usato 1==lax-friederichs, 2==Rusanov
    bordo : tipo condizioni al bordo 1==free_flow, 2==periodiche
    Vmax : velocità massima
    Umax : densità massima
    f : funzioni del flusso
    l : autovalori
    chiusura : tipo della chiusura usata 1==Greenshields, 2==Brurgers, 3==Greenberg
    dim : dimensione del problema
    Returns
    -------
    U : densità senza nodi fantasma.
    movie : grafico video, serve solo a farlo partire
    '''
    def s(flusso, Un):
        if flusso in ['LF', 'Lax-Friederichs', '1']:  return np.array([dx / (2 * dt) for i in range(N + 1)]) #dimensione N+2
        elif flusso in ['R', 'Rusanov', '2']:
            LI = [li(Un)[:-1] for li in l] #autovalori in ogni bordo, l'ultimo non serve
            IL = [li(Un)[1:] for li in l] #autovalori rollati di -1 su ogni bordo, il primo diventa ultimo e non serve
            L = np.max(np.abs(np.stack((LI + IL))), axis = 0) #LI+IL somma tra liste!!! (append)
            return L
        else:   ValueError('Flusso non trovato!')
        
    def condBordo(bordo, u, n):
        if bordo in ['free_flow', 'ff', '1']:
            u[n, 0] = u[n, 1]
            u[n, N + 1] = u[n, N]
        elif bordo in ['periodiche', 'p', '2']:
            u[n, 0] = u[n, N]
            u[n, N + 1] = u[n, 1]
        else:
            ValueError('Condizione al bordo non trovata!')
        return u

    dx = (b - a) / N #grandezza degli intervalli
    xc = a + (np.arange(0, N + 2) - 1/2) * dx #centri degli intervalli, ovvero gli x_j
    u = [np.zeros((Nt + 1, N + 2)) for i in range(dim)]
    
    for d in range(dim):
        u[d][0, 1: N+1] = u0[d](xc[1: N+1]) #densità iniziale della specie i
        u[d] = condBordo(bordo, u[d], 0) #condizioni al bordo per la specie i

    Dt = [] #salvo tutti i passi temporali anche se servo solo nel video
    n = 0
    t = 0
    Tt = [t] #salvo tutti i tempi anche se serve solo nel video
    while t < T and n < Nt:
        U = [ud[n, 1:N+1] for ud in u] #serve solo per calcolare la cfl e s, non posso mettere u perché non devono esserci i nodi fantasma
        dt = C * dx / np.max(np.abs([li(U) for li in l])) #condizione CFL massima
        if t + dt > T:
            dt = T - t
            Dt.append(dt)
        else:
            Dt.append(dt)
            
        Un = [ud[n] for ud in u] #Un è la u al tempo n, compresi i nodi fantasma
        S = s(flusso, Un)
        F = np.zeros((dim, N+1)) #flussi sul bordo degli intervalli
        for d in range(dim):
            #np.convolve con [1,1] è come np.diff ma fa la somma invece della differenza
            F[d] = np.convolve(f[d](Un), [1, 1], mode = 'valid') / 2 - S * np.diff(u[d][n]) / 2 #Dimensione N+1
            u[d][n + 1, 1: N+1] = u[d][n, 1: N+1] - dt / dx * np.diff(F[d]) #Dimensione N
            u[d] = condBordo(bordo, u[d], n+1)
            
        n += 1
        t = t + dt
        Tt.append(t)
    
    if n < Nt:
        #tolgo le righe in eccesso di u
        for d in range(dim):
            u[d] = u[d][:n+1]
    else:
        print(f'Attenzione! Hai raggiunto il numero massimo di iterazioni Nmax = {Nt}.')
    
    #ATTENZIONE!!! IL GRAFICO NON è GENERALE IN DIMENSIONE dim
    save = 'immagini_video/macro/multi/multi.7.3.'
    legenda = ['auto', 'camion']
    #Grafico auto-camion
    graficoTempo_t(xc[1: N+1], u[0][-1, 1: N+1], t, a, b, 'Densità', xc[1: N+1], u[1][-1, 1: N+1], legenda, save+'0.png') #Grafico al tempo finale
    movie1 = video(xc[1: N+1], u[0][:, 1: N+1], Dt, Tt, a, b, n, 'Densità', xc[1: N+1], u[1][:, 1: N+1], legenda, save+'3.mp4')
    #Grafico insieme
    graficoTempo_t(xc[1: N+1], u[0][-1, 1: N+1] + u[1][-1, 1: N+1], t, a, b, 'Densità', save=save+'2.png')
    movie2 = video(xc[1: N+1], u[0][:, 1: N+1] + u[1][:, 1: N+1], Dt, Tt, a, b, n, 'Densità', save=save+'4.mp4')
        
    return u, (movie1, movie2) #tolgo i nodi fanstasma dalla soluzione



def graficoTempo_t(x, u, t, a, b, nome, xs = [], sol = [], legenda = '', save=''):
    plt.figure()
    plt.plot(x, u)
    if sol != []:
        plt.plot(xs, sol, 'o', markerfacecolor = 'none')
    if legenda != '':
        plt.legend(legenda)
    plt.xlim(a-0.1, b+0.1)
    plt.ylim(-0.1, np.max(u)+0.1)
    plt.title(f'{nome} al tempo finale {t}')
    plt.xlabel('Spazio')
    plt.ylabel(nome)
    # plt.savefig(save)

def video(x, u, Dt, Tt, a, b, Nt, nome, xs = [], sol = [], legenda = '', save=''):
    fig, ax = plt.subplots()
    ax.set_xlim(a-0.1, b+0.1)
    ax.set_ylim(-0.1, np.max(u)+0.1)
    ax.set_xlabel('Spazio')
    ax.set_ylabel(nome)
    line, = ax.plot([], []) # crea la linea del grafico vuota
    if sol != []:
        line_sol, = ax.plot([], [], 'o', markerfacecolor = 'none') # crea la linea del grafico vuota per sol
    if legenda != '':
        plt.legend(legenda)
    def update(frame):
        line.set_data(x, u[frame]) # aggiorna i dati della linea con i nuovi valori
        if sol != []:
            line_sol.set_data(xs, sol[frame]) # aggiorna sol
        ax.set_title(f'Tempo: {Tt[frame]:.2f}')
        return line, # è necessario restituire la linea come oggetto aggiornato
    movie = anm.FuncAnimation(fig, update, frames = Nt+1, interval = np.mean(Dt) * 1000) #interval si puo cambiare senza problemi
    # movie.save(save)
    return movie