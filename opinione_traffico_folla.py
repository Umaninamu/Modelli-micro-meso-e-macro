# -*- coding: utf-8 -*-

import numpy as np
import cmath #serve per tanh
import matplotlib.pyplot as plt
import matplotlib.animation as anm
import multiprocessing

def eulero(f, t, u_0, start):
    """
        input:
            f: funzione R x N -> R
            t: nodi temporali in numpy array di dimensione N
            u_0: dati iniziali
            start: indice da considerare
        output:
            U soluzione in numpy arrays di dimensione N
        dettagli:
            la funzione usa Euslero per risolvere il problema ODE:
                u' = f(u,t) f per t_k in [t[0], t[-1]]
                u(0) = u_0
            la funzione f ha in input un intero k, f(u, k) = f(u, t_k)
            t_k è il valore indicato dall'indice start+k
    """
    U = np.empty(len(t))
    U[0] = u_0
    for i in range(len(t) - 1):
        U[i + 1] = U[i] + (t[i + 1] - t[i]) * f(U[i], i + start)
    return U


def heun(f, t, u_0, start):
    """
        input:
            f: funzione R x N -> R
            t: nodi temporali in numpy array di dimensione N
            u_0: dati iniziali
            start: indice da considerare
        output:
            U soluzione in numpy arrays di dimensione N
        dettagli:
            la funzione usa Heun per risolvere il problema ODE:
                u' = f(u,t) f per t_k in [t[0], t[-1]]
                u(0) = u_0
            la funzione f ha in input un intero k, f(u, k) = f(u, t_k)
            t_k è il valore indicato dall'indice start+k
    """
    U = np.empty(len(t))
    U[0] = u_0
    for i in range(len(t) - 1):
        U[i + 1] = U[i] + (t[i + 1] - t[i]) * f(U[i], i + start)
        U[i + 1] = U[i] + (t[i + 1] - t[i]) / 2 * (f(U[i], i) + f(U[i + 1], i + 1 + start))
    return U

def heunVet(x, dt, f, xT):
    '''
    input:
        x : vettore dei dati al tempo precedente (1, N)
        dt : passo temporale
        f : function handle
        xT : copia di x sulle colonne N volte (N, N)

    output:
        x : soluzione al tempo successivo
    dettagli:
        esegue il metodo di heun per dei vettori
    '''
    fx = f(xT)
    xT = np.tile(x + dt * fx, (len(x), 1)) #aggiorno xT
    x = x + dt / 2 * (fx + f(xT))
    return x

def opinion_HegselmannKrause_numsol(N, x0, T, dt, interazione, eps, leader):
    """
        input:
            N: numero di agenti
            x0: dati iniziali in [0,1]
            T: tempo finale
            dt: passo temporale
            interaction: tipo di interazione simmetrica, non simmetrica
            eps: parametro del modello
        output:
            T: nodi temporali
            X: soluzione, valore delle opinioni
            A: matrice in t, x, x
        dettagli:
            la funzione usa il metodo di heun per calcolare la soluzione 
            numerica per il modello delle opinioni di Hegselmann-Krause
    """
    Nt = int(T / dt) # numero di intervalli temporali
    x = np.zeros((Nt + 1, N))
    x[0] = x0
    # in X[i] è presente il valore approssimato della funzione al tempo i-esimo
    # X[i][j] è il valore approssimato al tempo i-esimo dell'agente j
    
    if interazione == 1:#Interazioni simmetriche
        Sigma = lambda Nij: np.array(N) #non cambia nel tempo
    elif interazione == 2:#Interazioni non-simmetriche
        Sigma = lambda Nij: np.sum(Nij, axis = 1) #calcolo sigma come il numero di opinioni vicine ad ogni agente
    else:
        raise ValueError("method not matched!")
    
    # A_ij(t_k, eps) = 1 / sigma_i se j è in Ni(t_k, eps) vicini dell'i-esima particella al tempo tempo k-esimo
    A = np.zeros((Nt + 1, N, N)) #Il tempo serve per calcolare gli autovalori
    for n in range(Nt):
        xt = np.tile(x[n], (N, 1)) #copio x N volte per trovare le distanze con gli altri agenti
        xT = xt.T
        xtxT = xt - xT
        Nij = abs(xtxT) <= eps #Matrice delle adiacenze, 1 se le opinioni sono vicine, 0 altrimenti
        sigma = Sigma(Nij)
        # A[n] = Nij / np.tile(sigma, (N, 1)) #copio sigma N volte per permettere la divisione
        A[n] = Nij / sigma
        if leader:
            #MIGLIORABILE IN MODO CHE NON RICREA Nij, però funziona quindi va bene
            Nij = abs(xtxT) <= 1 #Il leader modifica tutte le opinioni, quindi eps == 1
            sigma = Sigma(Nij)
            # A[n, 0, :] = (Nij / np.tile(sigma, (N, 1)))[0]
            A[n, 0, :] = 0 # A[n, 0, :] sono le opinioni che influenzano il leader
            A[n, :, 0] = (Nij / np.tile(sigma, (N, 1)))[0] #A[n, :, 0] sono le opinioni influenzate dal leader
        #Calcolo le opinioni al passo successivo con heun
        #prodotto scalare tra la riga i di A e la differenza x - xi
        #si puo anche fare np.dot(A[n], xt-xT) e prendere la diagonale, con xT ricalcolato
        f = lambda xi: np.array([np.dot(A[n][i], (xt - xi)[i]) for i in range(N)]) #xi è xT ricalcolato
        x[n + 1] = heunVet(x[n], dt, f, xT)
        # if leader:
        #     #se l'opinione 0 è il leader, non cambia mai. In teoria non serve
        #     x[n + 1, 0] = x0[0]
    #Calcolo la A al tempo finale per gli autovalori
    xt = np.tile(x[Nt], (N, 1)) #copio x N volte per trovare le distanze con gli altri agenti
    Nij = abs(xt - xt.T) <= eps #Matrice delle adiacenze, 1 se le opinioni sono vicine, 0 altrimenti
    sigma = np.sum(Nij, axis = 1) #calcolo sigma come il numero di opinioni vicine ad ogni agente
    A[Nt] = Nij / np.tile(sigma, (N, 1)) #copio sigma N volte per permettere la divisione, A è simmetrica
    # if leader:
    #     Nij = abs(xtxT) <= 1 #Il leader modifica tutte le opinioni, quindi eps == 1
    #     sigma = Sigma(Nij)
    #     # A[n, 0, :] = (Nij / np.tile(sigma, (N, 1)))[0]
    #     A[n, :, 0] = (Nij / np.tile(sigma, (N, 1)))[0] #basta questo perché A[n, 0, :] sono le opinioni che influenzano il leader
           
            
           
            
    #VECCHIA VERSIONE
    # Nt = int(T / dt) + 1 # numero di nodi temporali
    # X = np.empty((Nt, N)) # matrice con Nt righe e N colonne
    # X[0] = x0
    # # in X[i] è presente il valore approssimato della funzione al tempo i-esimo
    # # X[i][j] è il valore approssimato al tempo i-esimo dell'agente j
    
    # # A_ij(t_k, eps) = 1 / sigma_i se j è in Ni(t_k, eps) vicini dell'i-esima particella al tempo tempo k-esimo
    # A = np.zeros((Nt, N, N))
    
    # if interazione == 2: #Interazioni non-simmetriche
    #     for k in range(Nt - 1):
    #         # calcolo Nmat, contenente i vari valori Ni(t_k, eps)
    #         Nmat = [[abs(X[k][j] - X[k][i]) <= eps for j in range(N)] for i in range(N)]
    #         # uso Nmat per inizializzare A[k]
    #         cardNmat = np.sum(Nmat, axis = 1) #sigma sono la cardinalità di Ni
    #         #Calcolo A sapendo che Nmat[i][j]==1o0 e cardNmat[i]==sigma[i]
    #         A[k] = [[Nmat[i][j] / cardNmat[i] for j in range(N)] for i in range(N)]
    #         # A[k] = A[k].T
            
    #         # concludo usando heun
    #         for i in range(N):
    #             f = lambda u, t : np.dot(A[k][i], X[k] - u)
    #             X[k + 1][i] = heun(f, [0, dt], X[k][i], k)[1]
    #     #Calcolo la A al tempo finale per gli autovalori
    #     A[Nt - 1] = [[Nmat[i][j] / cardNmat[i] for j in range(N)] for i in range(N)]
    #     # A[Nt - 1] = A[Nt - 1].T
                
    # elif interazione == 1: #Interazioni simmetriche
    #     for k in range(Nt - 1):
    #         #Calcolo A sapendo che N==sigma[i] per ogni i
    #         A[k] = [[(abs(X[k][j] - X[k][i]) <= eps) / N for j in range(N)] for i in range(N)]
    #         # A[k] = A[k].T
            
    #         # concludo usando heun
    #         for i in range(N):
    #             f = lambda u, t: np.dot(A[k][i], X[k] - u)
    #             X[k + 1][i] = heun(f, [0, dt], X[k][i], k)[1]
    #     #Calcolo la A al tempo finale per gli autovalori, NON SERVE PERCHE CASO SIMMETRICO
    #     A[Nt - 1] = [[(abs(X[k][j] - X[k][i]) <= eps) / N for j in range(N)] for i in range(N)]
    #     # A[Nt - 1] = A[Nt - 1].T
    # else:
    #     raise ValueError("method not matched!")
    
    return np.arange(0, T + dt, dt), x, A







def traffic_FTL_OVM_numsol(N, x0, v0, L, alpha, beta, T, dt, ordine, w, intVei, l):
    """
        input:
            N: numero di veicoli
            x0: posizioni iniziali in [0, L]
            v0: velocita iniziali
            L: lunghezza della strada
            alpha, beta: coefficienti del modello
            T: tempo finale
            dt: passo temporale
            ordine: ordine del metodo, 1=eulero, 2=heun
            w: coefficiente di diminuzione della velocita a t=100
            intVei: 1 se è presente il veicolo intelligente
            l: lunghezza dei veicoli
        output:
            x, v: posizioni e velocità
        dettagli:
            la funzione usa il metodo di eulero o di heun per calcolare 
            la soluzione numerica per il modello del traffico FTL e Bando
    """
    Nt = int(T / dt) # Numero di intervalli temporali
    dt = T / Nt # Ricalcolo il passo temporale
    x = np.empty((Nt + 1, N))
    v = np.empty((Nt + 1, N))
    x[0] = x0
    v[0] = v0
    fx = fv = np.empty(N)
    cambio = False # False per t<100, diventa True quando la velocità cambia
    xx = np.empty((Nt + 1, N)) #matrice delle distanze
    for n in range(Nt):
        
        #np.roll sposta gli elementi di una posizione in avanti mettendo l'ultimo in prima posizione 
        #perché Strada circolare, primo == ultimo
        dx = np.diff(np.append(x[n], x[n][0])) #vettore delle distanze al tempo n, una è negativa perché è tra il primo e l'ultimo
        dx = (dx > 0) * dx + (dx < 0) * dx % L #MIGLIORABILE, guarda tutto il vettore per periodicizzare l'unica distanza negativa
        dv = np.diff(np.append(v[n], v[n][0])) # vettore delle velocità relative al tempo n-1
        xx[n] = dx #distanze
        #x' = v vettore
        fx = v[n]
        #v' = f vettore
        ftl = beta * dv / (dx ** 2)
        ovm = alpha * (np.array(list(map(lambda d: V(d, l), dx))) - v[n])
        if (n + 1) * dt >= 600 and intVei: #se veicolo intelligente
            ovm[(N-1)//2] = alpha * (V(np.mean(dx), l) - v[n, (N-1)//2])
        fv = ftl + ovm
        
        #Fa sempre Eulero perché serve per heun
        #Eulero esplicito
        x[n + 1] = (x[n] + dt * fx) % L #MODULO L
        v[n + 1] = v[n] + dt * fv
        if ordine == 2:
            #Calcolo le distanze al tempo successivo con eulero
            DX = np.diff(np.append(x[n + 1], x[n + 1][0]))#vettore delle distanze al tempo n, una è negativa perché è tra il primo e l'ultimo
            # DX = (x[n + 1] - np.roll(x[n + 1], 1)) #
            DX = (DX > 0) * DX + (DX < 0) * DX % L #MIGLIORABILE, guarda tutto il vettore per periodicizzare l'unica distanza negativa
            DV = np.diff(np.append(v[n + 1], v[n + 1][0]))
            # DV = v[n + 1] - np.roll(v[n + 1], 1) # vettore delle velocità relative al tempo n
            #Calcolo f al tempo successivo con eulero
            FX = v[n + 1]
            ftl = beta * DV / (DX ** 2)
            ovm = alpha * (np.array(list(map(lambda d: V(d, l), DX))) - v[n + 1])
            if (n + 1) * dt >= 600 and intVei: #se veicolo intelligente
                ovm[(N-1)//2] = alpha * (V(np.mean(dx), l) - v[n + 1, (N-1)//2])
            FV = ftl + ovm
            #Heun
            x[n + 1] = (x[n] + dt / 2 * (fx + FX)) % L #MODULO L
            v[n + 1] = v[n] + dt / 2 * (fv + FV)
        
        #se t[n] >= 100, cambia la velocità del veicolo i==N-1/2
        if (n + 1) * dt >= 100 and not cambio: #n+1 perché viene definito alla fine invece che all'inizio
            v[n + 1][(N - 1) // 2] = w * V(dx[(N - 1) // 2], l)
            fx = v[n + 1]
            x[n + 1] = (x[n] + dt * fx) % L #MODULO L
            cambio = True
    xx[Nt] = dx #distanze al tempo finale
    
    
    '''GRAFICI'''
    t = [i * dt for i in range(Nt + 1)] #nodi temporali
    
    
    savepath = 'immagini_video/micro/Traffico/'
    num = input('numero da salvare (questo messaggio NON dovrebbe comparire. Premi INVIO): ')
    if num == '':   salva = False
    else:   salva = True
    
    #Grafico della velocità del veicolo j
    velocitaJ(t, v, T, N, savepath+f'traffico.2.{num}.0.png', salva)
    # Grafico dei veicoli sulla strada circolare
    movie1 = graficoStradaCircolare(x, L, Nt, dt, l, savepath+f'traffico.2.{num}.1.mp4', salva)
    # movie1 = stradaCircolareVeloce(x, L, Nt, t, dt)
    
    #Grafico della densità e della velocità con i veicoli su strada rettilinea
    movie2 = graficoDensita(x, Nt, N, t, dt, xx, L, l, savepath+f'traffico.2.{num}.2.mp4', salva)
    movie3 = graficoVelocità(x, Nt, N, t, dt, v, L, l, savepath+f'traffico.2.{num}.3.mp4', salva)
    
    # # Crea un pool di processi
    # pool = multiprocessing.Pool()

    # # Esegui le righe in parallelo utilizzando il pool di processi
    # movie1 = pool.apply_async(graficoStradaCircolare, (x, L, Nt, dt, l, savepath+'traffico.2.2.1.mp4', salva))
    # movie2 = pool.apply_async(graficoDensita, (x, Nt, N, t, dt, xx, L, l, savepath+'traffico.2.2.2.mp4', salva))
    # movie3 = pool.apply_async(graficoVelocità, (x, Nt, N, t, dt, v, L, l, savepath+'traffico.2.2.3.mp4', salva))

    # # Attendere il completamento di tutti i processi
    # movie1.get()
    # movie2.get()
    # movie3.get()

    # # Chiudi il pool di processi
    # pool.close()
    # pool.join()
    
    
    
    
    return x, v, (movie1, movie2, movie3)
    
def V(dx, l):
    """
    input:
        V1, V2 : velocità, V1-V2 minima velocita attesa, V1+V2 massima velocita
        C1, C2 : parametri
        dx : distanza tra i veicoli
        l : lunghezza dei veicoli
    output:
        y : velocità
    dettagli:
        Calcola V = max(0, y)
    """
    V1, V2 = 6.75, 7.91
    C1, C2 = 0.13, 1.57
    # l = 5
    y = max(0, V1 + V2 * np.real(cmath.tanh(C1 * (dx - l) - C2)))
    return y

def velocitaJ(t, v, T, N, savename, salva):
    V1, V2 = 6.75, 7.91 #servono solo per i grafici
    j = int((N - 1)/2) #numero del veicolo stampato
    plt.figure
    plt.plot(t, [vel[j] for vel in v], label = 'Velocità reale')
    plt.plot(t, [V2 + V1 for i in range(len(t))], label = 'Velocità massima')
    # plt.plot(t, [V2 - V1 for i in range(len(t))], label = 'Velocità minima attesa')
    plt.xlabel('tempo')
    plt.ylabel('velocità')
    plt.xlim([0, T])
    plt.ylim([0, 1.5 * (V2 + V1)])
    plt.title(f'Velocità del veicolo {j: d}')
    plt.legend()
    if salva:
        plt.savefig(savename)
    plt.show
    
def stradaCircolareVeloce(x, L, Nt, t, dt):
    plt.figure
    fig, ax = plt.subplots()
    phi = x
    r = L / (2 * np.pi)
    X = np.cos(phi / r) * r
    Y = np.sin(phi / r) * r
    df = np.stack((X, Y), axis = 2) # df è l'i-esimo frame
    ax.set_xlim(-1.5 * r, 1.5 * r)
    ax.set_ylim(-1.5 * r, 1.5 * r)
    colori = ['b']*((len(X[0])-1)//2) + ['r'] + ['b']*(len(X[0])//2) # Lista dei colori, in teoria colora il veicolo 59
    sc = ax.scatter(X[0], Y[0], s = 5, c = colori)
    i = 0
    while i < Nt + 1:
        ax.set_title(f'Tempo: {t[i]:.2f}')
        sc.set_offsets(df[i])
        i += max(1, int( (1) / (dt) )) #cambiare per velocizzare o rallentare il grafico
        fig.canvas.draw_idle()
        plt.pause(0.05) #NON DIMINUIRE!!!
        
        
        
        
def graficoDensita(x, Nt, N, t, dt, xx, L, l, savename, salva):
    # l = 5 # lunghezza dei veicoli
    rho = l / xx
    fig, ax = plt.subplots()
    Y = np.zeros(N)
    ax.set_xlim(-10, L + 10)
    ax.set_ylim(-0.5, np.max(rho) + 0.5)
    lines = [ax.plot([], [], 'b', marker='o', markersize=l/2)[0] for _ in range(N)]
    lines[N // 2].set_color('r')  # il veicolo centrale è rosso
    line_rho, = ax.plot([], [])
    for i in range(N):
        lines[i].set_data(x[0][i], Y[i])
    def update(frame):
        ax.set_title(f'Tempo: {t[frame]:.2f}')
        line_rho.set_data(x[0], rho[frame])
        return line_rho,
    
    # movie = anm.FuncAnimation(fig, update, frames=Nt + 1, interval=dt * 100)
    movie = anm.FuncAnimation(fig, update, frames = range(0,Nt + 1,10), interval = dt * 100)
    plt.xlabel('Spazio')
    plt.ylabel('Densità')
    if salva:
        movie.save(savename, writer='ffmpeg')
    # plt.pause(0.05)  # NON DIMINUIRE!!!
    return movie


def graficoVelocità(x, Nt, N, t, dt, v, L, l, savename, salva):
    fig, ax = plt.subplots()
    Y = np.zeros(N)
    ax.set_xlim(-10, L + 10)
    ax.set_ylim(-0.5, np.max(v) + 0.5)
    lines = [ax.plot([], [], 'b', marker='o', markersize=l/2)[0] for _ in range(N)]
    lines[N // 2].set_color('r')  # il veicolo centrale è rosso
    line_v, = ax.plot([], [])
    for i in range(N):
        lines[i].set_data(x[0][i], Y[i])
    def update(frame):
        ax.set_title(f'Tempo: {t[frame]:.2f}')
        line_v.set_data(x[0], v[frame])
        return line_v,
    
    # movie = anm.FuncAnimation(fig, update, frames=Nt + 1, interval=dt * 100)
    movie = anm.FuncAnimation(fig, update, frames=range(0,Nt + 1,10), interval=dt * 100)

    plt.xlabel('Spazio')
    plt.ylabel('Velocità')
    if salva:
        movie.save(savename, writer='ffmpeg')
    # plt.pause(0.05)  # NON DIMINUIRE!!!
    return movie


def graficoStradaCircolare(x, L, Nt, dt, l, savename, salva):
    def update(frame):
        ax.set_title(f'Tempo: {frame * dt:.2f}')
        for i in range(N):
            line[i].set_data([X[frame, i]], [Y[frame, i]])
        return line
    l = l / 2  # lunghezza dei veicoli == 5, l = raggio dei veicoli 2.5
    fig, ax = plt.subplots()
    N = len(x[0])  # numero di veicoli
    phi = x
    r = L / (2 * np.pi)
    X = np.cos(phi / r) * r
    Y = np.sin(phi / r) * r
    ax.set_xlim(-1.5 * r, 1.5 * r)
    ax.set_ylim(-1.5 * r, 1.5 * r)
    # ax.plot crea una linea per ogni veicolo
    line = [ax.plot([], [], 'b', marker='o', markersize=l)[0] for _ in range(N)]
    line[N // 2].set_color('r')  # il veicolo centrale è rosso
    # movie = anm.FuncAnimation(fig, update, frames=Nt + 1, interval=dt * 100)
    movie = anm.FuncAnimation(fig, update, frames=range(0,Nt + 1,10), interval=dt * 100)
    if salva:
        movie.save(savename, writer='ffmpeg')
    return movie



def graficoPerSalvare(x, r, N, W, Wx, Wy, Nt, dt):
    def update(frame):
        ax.set_title(f'Tempo: {frame*dt:.2f}')
        for i in range(N):
            pedoni[i].center = ((x[frame, i, 0], x[frame, i, 1]))
        return pedoni
    plt.figure
    fig, ax = plt.subplots()
    plt.xlim(-1+Wx[0], 1+Wx[1])
    plt.ylim(-0.5+Wy[0], 0.5+Wy[1])
    # plt.Circle disegna cerchi(coordinate del centro, raggio, colore), la prima meta dei pedoni è blu, la seconda è rossa
    pedoni = [plt.Circle((x[0, i, 0], x[0, i, 1]), radius = r[i], color = 'b') for i in range(N//2)] + [plt.Circle((x[0, i, 0], x[0, i, 1]), radius = r[i], color = 'r') for i in range(N//2, N)]
    Wvert = W[2] + W[3]
    Woriz = W[0] + W[1]
    for muro in Woriz: #cicla sui muri orizzontali
        plt.plot([muro[0][0], muro[0][1]], [muro[1], muro[1]], 'black')
    for muro in Wvert: #cicla sui muri verticali
        plt.plot([muro[0], muro[0]], [muro[1][0], muro[1][1]], 'black')
    for agente in pedoni:
        ax.add_patch(agente)
    movie = anm.FuncAnimation(fig, update, frames = Nt+1, interval = dt * 1000)
    # movie = anm.FuncAnimation(fig, update, frames = [500], interval = dt * 1000)
    # movie = anm.FuncAnimation(fig, update, frames = range(0,Nt + 1,10), interval = dt * 100)
    plt.show()
    # movie.save('immagini_video/micro/Folla/folla.3.1.1.mp4')
    return movie
    


def graficoVeloce(W, Wx, Wy, x, r, dt, Nt):
        plt.figure
        fig, ax = plt.subplots()
        ax.set_xlim(-1+Wx[0], 1+Wx[1])
        ax.set_ylim(-0.5+Wy[0], 0.5+Wy[1])
        colori = ['b']*((len(x[0]))//2) + ['r']*(len(x[0])//2) # Lista dei colori, meta dei pedoni sono blu e meta rossi
        sc = ax.scatter(x[0, :, 0], x[0, :, 1], s = r, c = colori)
        Wvert = W[2] + W[3]
        Woriz = W[0] + W[1]
        for muro in Woriz: #cicla sui muri orizzontali
            plt.plot([muro[0][0], muro[0][1]], [muro[1], muro[1]], 'black')
        for muro in Wvert: #cicla sui muri verticali
            plt.plot([muro[0], muro[0]], [muro[1][0], muro[1][1]], 'black')
        i = 0
        while i < Nt + 1:
            ax.set_title(f'Tempo: {i*dt:.2f}')
            sc.set_offsets(x[i])
            # i += max(1, int( (1) / (dt) )) #cambiare per velocizzare o rallentare il grafico
            i += 1
            fig.canvas.draw_idle()
            plt.pause(0.05) #NON DIMINUIRE!!!



def crowd_social_force_numsol(N, Nt, dt, x, v, r, m, tau, Ap, Aw, B, K, k, W, vDes, dirDes, seguiPorta, P, Wp, Wx, Wy):
    '''
    input:
        N: numero di agenti
        Nt: numero di intervalli temporali
        dt: passo temporale
        x: vettore delle posizioni (Nt, N, 2)
        v: vettore delle velocita (Nt, N, 2)
        r: vettore dei raggi dei pedoni (N, 1)
        m: vettore delle masse dei pedoni (N, 1)
        tau: vettore dei tempi di reazione (N, 1)
        Ap, Aw: vettori dei coefficienti di interazione tra pedoni e muri (N, 1)
        B, K, k: vettori di coefficienti (N, 1)
        W: lista con i muri (Walto, Wbasso, Wsinistra, Wdestra)
        Wp: lista con posizione della porta
        vDes: velocita desiderata
        dirDes: velocita desiderata
        seguiPorta: 1 se i pedoni devono seguire la porta, 0 altrimenti
        P: coordinate della porta
        Wx, Wy: dimensioni della stanza
    output:
        x: vettore delle posizioni (Nt, N, 2)
        v: vettore delle velocita (Nt, N, 2)
    dettagli:
        la funzione usa il metodo di eulero per calcolare la soluzione 
        numerica per il modello della dinamica della folla
    '''
    g = lambda M: np.maximum(0, M)
    for n in range(Nt):
        # print(n)
        fx = v[n]
        #Eulero per trovare la posizione
        x[n + 1] = x[n] + dt * fx
        
        #CALCOLO fd
        #matrice con la direzione desiderata, se non c'è la porta dirDes è dato in input
        #ATTENZIONE!!! funziona solo se le porte sono a destra o a sinistra
        if seguiPorta: #if not seguiPorta dirDes non cambia mai: punto 1 dell'esercizio
            dXP = x[n] - P #distanza tra le coordinate tra x e la porta
            distXP = np.linalg.norm(dXP, axis = 1) #distanza tra x e la porta
            #(-1) ** (P[0]==Wx[0]) è -1 se la porta è a sinistra, 1 se è a destra. Sinistra -> sotto, Destra -> sopra Se porta è sopra o sotto
            # dirDesX,Y diventano costanti [+-1,0] o [0,+-1] se il pedone esce dalla porta
            dirDesX = np.where((Wx[0] < x[n, :, 0]) & (x[n, :, 0] <  Wx[1]), -dXP[:, 0] / distXP, (-1) ** (P[0]==Wx[0])) #Mettere 0 all'ultimo valore se porta sopra o sotto
            dirDesY = np.where((Wy[0] < x[n, :, 1]) & (x[n, :, 1] <  Wy[1]), -dXP[:, 1] / distXP, 0) #Mettere (-1) ** (P[0]==Wy[0]) all'ultimo valore se porta sopra o sotto
            dirDes = np.dstack((dirDesX, dirDesY)) #direzione verso la porta
            
        #np.newaxis crea una nuova dimensione. Serve solo per permettere le operazioni elemento per elemento
        fd = m[:, np.newaxis] / tau[:, np.newaxis] * (vDes[:, np.newaxis] * dirDes - v[n]) #spinta verso la direzione desiderata
        
        #CALCOLO fr
        #matrice delle distanze al tempo n, ha zeri sulla diagonale ed è simmetrica
        xt = np.tile(x[n], (N, 1, 1)) #copio x[n] N volte
        xT = np.transpose(xt, (1, 0, 2))
        xtxT = xt - xT #faccio la differenza con la trasposta per trovare le distanze
        dist = np.linalg.norm(xtxT, axis = 2)
        #matrice con i versori diretti tra i e j, ha 0 sulla diagonale (grazie a where) ed è simmetrica
        #np.dstack aggiunge il secondo elemento alla fine del primo in altezza
        #np.where sostituisce gli elementi con la proprieta nella prima posizione con gli elementi nella seconda posizione, altrimente usa la terza posizione
        nij = np.dstack((xtxT[:, :, 0], xtxT[:, :, 1]) / np.where(dist == 0, np.inf, dist))
        #matrice con le tangenti ai versoni nij
        tij = np.array([-nij[:, :, 1], nij[:, :, 0]]) #dimensioni sbagliate
        tij = np.transpose(tij, (1, 2, 0)) #traspongo per avere le dimensioni giuste
        #matrice delle differenze delle velocità al tempo n, ha zeri sulla diagonale ed è anti-simmetrica
        vt = np.tile(v[n], (N, 1, 1)) #copio v[n] N volte
        vT = np.transpose(vt, (1, 0, 2))
        distVel = vT - vt
        #matrice con le dimensioni dei pedoni rij=ri+rj, quindi è la distanza minima tra i e j, simmetrica
        rt = np.tile(r, (N, 1)) #copio r N volte
        rT = rt.T
        R = rt + rT
        #queste sono cose per scrivere meglio
        Rdist = R - dist 
        ABK = Ap * np.exp((Rdist) / B) + K * g(Rdist)
        dVt = distVel * tij
        kg = k * g(Rdist)
        #Trovo la matrice FR di cui devo fare la somma sulle j
        FRx = nij[:, :, 0] * ABK + dVt[:, :, 0] * kg #i segni sono opposti ma li cambio in sum
        FRy = nij[:, :, 1] * ABK + dVt[:, :, 1] * kg #i segni sono opposti ma li cambio in sum
        fr = np.dstack((np.sum(FRx, axis = 0), np.sum(FRy, axis = 0))) #axis=0 per cambiare i segni (perche sono matrici anti-simmetriche)
        
        #CALCOLO fw
        # matrice delle distanze dai muri al tempo n, ha +inf se c'è la porta o non c'è il muro (quando il muro non è continuo)
        #In realtà i pedoni vedono sempre tutti i muri, anche quando sono dall'altra parte dell'ostacolo
        distWalto = np.zeros((len(W[0]), N)) + np.inf
        distWbasso = np.zeros((len(W[1]), N)) + np.inf
        distWsinistra = np.zeros((len(W[2]), N)) + np.inf
        distWdestra = np.zeros((len(W[3]), N)) + np.inf
        for i in range(N): #cicla sui pedoni, Calcola le distanze dai muri
        #+-r[i] Serve a non far passare i pedoni attraverso i muri. In particolare serve per non far passare i pedoni attraverso una porta troppo piccola
            j = 0 #indica il muro
            for muro in W[0]: #cicla sui muri orizzontali in alto rispetto al pedone
                if muro[0][0]-r[i] <= x[n][i][0] <= muro[0][1]+r[i]: #serve solo se ci sono porte, perche il muro non coprirebbe tutto l'intervallo
                    distWalto[j][i] = abs(x[n][i][1] - muro[1]) #distanza x tra agente i e il muro
                    j += 1
            j = 0
            for muro in W[1]: #cicla sui muri orizzontali in basso rispetto al pedone
                if muro[0][0]-r[i] <= x[n][i][0] <= muro[0][1]+r[i]: #serve solo se ci sono porte, perche il muro non coprirebbe tutto l'intervallo
                    distWbasso[j][i] = abs(x[n][i][1] - muro[1]) #distanza y tra agente i e il muro
                    j += 1
            j = 0
            for muro in W[2]: #cicla sui muri verticali a sinistra rispetto al pedone
                if muro[1][0]-r[i] <= x[n][i][1] <= muro[1][1]+r[i]: #serve solo se ci sono porte, perche il muro non coprirebbe tutto l'intervallo
                    distWsinistra[j][i] = abs(x[n][i][0] - muro[0]) #distanza x tra agente i e il muro
                    j += 1
            j = 0
            for muro in W[3]: #cicla sui muri verticali a destra rispetto al pedone
                if muro[1][0]-r[i] <= x[n][i][1] <= muro[1][1]+r[i]: #serve solo se ci sono porte, perche il muro non coprirebbe tutto l'intervallo
                    distWdestra[j][i] = abs(x[n][i][0] - muro[0]) #distanza x tra agente i e il muro
                    j += 1
        FWxsinistra = np.zeros(N)
        FWxdestra = np.zeros(N)
        FWyalto = np.zeros(N)
        FWybasso = np.zeros(N)
        #i try except servono perche np.sum da errore se distW hanno una sola dimensione (quando c'è solo un muro)
        try:    FWxsinistra = np.sum(np.exp((np.tile(r, (len(W[2]), 1)) - distWsinistra) / B), axis = 0)
        except: FWxsinistra = np.exp((r - distWsinistra) / B)
        try:    FWxdestra = np.sum(np.exp((np.tile(r, (len(W[3]), 1)) - distWdestra) / B), axis = 0)
        except: FWxdestra = np.exp((r - distWdestra) / B)
        try:    FWyalto = np.sum(np.exp((np.tile(r, (len(W[0]), 1)) - distWalto) / B), axis = 0)
        except: FWyalto = np.exp((r - distWalto) / B)
        try:    FWybasso = np.sum(np.exp((np.tile(r, (len(W[1]), 1)) - distWbasso) / B), axis = 0)
        except: FWybasso = np.exp((r - distWbasso) / B)
        FWx = FWxsinistra - FWxdestra #sto facendo *niw
        FWy = FWybasso - FWyalto #sto facendo *niw
        fw = np.dstack((Aw * FWx, Aw * FWy))
        
        fv = fd + fr + fw
        #Eulero per trovare la velocità
        v[n + 1] = v[n] + dt * fv
        
    #GRAFICO
    movie = graficoPerSalvare(x, r, N, W, Wx, Wy, Nt, dt)
    # graficoVeloce(W, Wx, Wy, x, r, dt, Nt)
    return x, v, movie
    
    