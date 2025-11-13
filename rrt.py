import math
import random
import time
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

class Node:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None

class RRT:
    def __init__(self, start, goal, obstacle, worldBounds, 
                 edgeLength, goalBias, maxiIterations):
        
        self.startNode = Node(start[0], start[1])
        self.goalNode = Node(goal[0], goal[1])
        
        self.obstacle = obstacle
        self.worldBounds = worldBounds
        
        self.edgeLength = edgeLength
        self.goalBias = goalBias
        self.maxiIterations = maxiIterations
        
        self.tree = [self.startNode]

    def compute(self):
        for i in range(self.maxiIterations):
            qRandCoords = self.getRandomSample()
            qNear = self.getNearestNode(qRandCoords)
            qNew = self.steer(qNear, qRandCoords)

            if not self.isEdgeInCollision(qNear, qNew):
                qNew.parent = qNear
                self.tree.append(qNew)

                if self.distance(qNew, self.goalNode) <= self.edgeLength:
                    if not self.isEdgeInCollision(qNew, self.goalNode):
                        self.goalNode.parent = qNew
                        return self.reconstructPath(), i + 1, len(self.tree)

        return None, self.maxiIterations, len(self.tree)

    def getRandomSample(self):
        if random.random() < self.goalBias:
            return (self.goalNode.x, self.goalNode.y)
        return (random.uniform(self.worldBounds[0], self.worldBounds[1]),
                random.uniform(self.worldBounds[2], self.worldBounds[3]))

    def getNearestNode(self, coords):
        minDist = float('inf')
        nearestNode = None
        for node in self.tree:
            dist = self.distance(node, coords)
            if dist < minDist:
                minDist = dist
                nearestNode = node
        return nearestNode

    def steer(self, fromNode, toCoords):
        dist = self.distance(fromNode, toCoords)
        
        if dist <= self.edgeLength:
            return Node(toCoords[0], toCoords[1])
        
        vecX = toCoords[0] - fromNode.x
        vecY = toCoords[1] - fromNode.y
        scale = self.edgeLength / dist
        
        newX = fromNode.x + vecX * scale
        newY = fromNode.y + vecY * scale
        
        return Node(newX, newY)

    def isCollision(self, node):
        ob = self.obstacle
        return ob[0] <= node.x <= ob[2] and ob[1] <= node.y <= ob[3]

    def isEdgeInCollision(self, node1, node2):
        dist = self.distance(node1, node2)
        numSteps = int(math.ceil(dist / 0.5))
        
        if numSteps == 0:
            return False

        vecX = (node2.x - node1.x) / numSteps
        vecY = (node2.y - node1.y) / numSteps

        for i in range(numSteps + 1):
            x = node1.x + i * vecX
            y = node1.y + i * vecY
            if self.isCollision(Node(x, y)):
                return True
        return False

    def reconstructPath(self):
        path = []
        current = self.goalNode
        while current is not None:
            path.append((current.x, current.y))
            current = current.parent
        return path[::-1]

    def distance(self, node1, node2Coords):
        if isinstance(node1, Node): p1 = (node1.x, node1.y)
        else: p1 = node1
        if isinstance(node2Coords, Node): p2 = (node2Coords.x, node2Coords.y)
        else: p2 = node2Coords
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def calculatePathLength(self, path):
        length = 0.0
        for i in range(len(path) - 1):
            length += self.distance(path[i], path[i+1])
        return length

    def visualize(self, path=None, lValue=None):
        fig, ax = plt.subplots()
        ax.set_xlim(self.worldBounds[0], self.worldBounds[1])
        ax.set_ylim(self.worldBounds[2], self.worldBounds[3])
        ax.set_aspect('equal')

        ob = self.obstacle
        width = ob[2] - ob[0]
        height = ob[3] - ob[1]
        rect = patches.Rectangle((ob[0], ob[1]), width, height, 
                                 linewidth=1, edgecolor='black', facecolor='gray')
        ax.add_patch(rect)

        ax.plot(self.startNode.x, self.startNode.y, 'go', markersize=10, label='Start')
        ax.plot(self.goalNode.x, self.goalNode.y, 'ro', markersize=10, label='Goal')

        for node in self.tree:
            if node.parent:
                ax.plot([node.x, node.parent.x],
                        [node.y, node.parent.y],
                        '-', color='c', linewidth=0.5)

        if path:
            pathX, pathY = zip(*path)
            ax.plot(pathX, pathY, 'b-', linewidth=2, label='Final Path')

        ax.legend()
        if lValue is not None:
            plt.title(f"RRT Planning (ℓ = {lValue})")
        else:
            plt.title("RRT Planning")
        plt.grid(True)
        plt.show() 


def runExperiment(lValue, seed, doVisualize=False):
    random.seed(seed)
    
    start = (25, 50)
    goal = (75, 50)
    worldBounds = [0, 100, 0, 100]
    obstacleDims = [45, lValue, 55, 100 - lValue]
    
    params = {
        "edgeLength": 2.5,
        "goalBias": 0.01,
        "maxiIterations": 10000
    }
    
    rrt = RRT(start, goal, obstacleDims, worldBounds, **params)
    path, iterations, numVertices = rrt.compute()
    
    if doVisualize:
        rrt.visualize(path, lValue=lValue) 
    
    if path:
        length = rrt.calculatePathLength(path)
        return True, iterations, numVertices, length
    else:
        return False, iterations, numVertices, None

def runAllTrials(lValue, numTrials=100):
    results = {
        'iterations': [],
        'vertices': [],
        'lengths': []
    }
    successCount = 0
    
    for i in range(numTrials):
        seed = time.time() + i
        success, iterations, vertices, length = runExperiment(lValue, seed)
        
        if success:
            successCount += 1
            results['iterations'].append(iterations)
            results['vertices'].append(vertices)
            results['lengths'].append(length)
            
    return results, successCount

def plotCharts(results1, results2, lVal1, lVal2):
    if not results1['iterations'] or not results2['iterations']:
        print("Not enough data for one or both worlds to create histograms.")
        return

    all_iterations = results1['iterations'] + results2['iterations']
    min_iter = np.min(all_iterations)
    max_iter = np.max(all_iterations)
    bins_iter = np.linspace(min_iter, max_iter, 30) 

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    
    ax1.hist(results1['iterations'], bins=bins_iter, alpha=0.7, label=f'ℓ = {lVal1}')
    ax1.set_title(f'Iterations for ℓ = {lVal1}')
    ax1.set_xlabel('Iterations')
    ax1.set_ylabel('Number of Paths')
    ax1.legend()

    ax2.hist(results2['iterations'], bins=bins_iter, alpha=0.7, label=f'ℓ = {lVal2}', color='orange')
    ax2.set_title(f'Iterations for ℓ = {lVal2}')
    ax2.set_xlabel('Iterations')
    ax2.legend()
    
    fig.suptitle('Histogram of Iterations to Find Path')
    plt.show() 

    all_vertices = results1['vertices'] + results2['vertices']
    min_vert = np.min(all_vertices)
    max_vert = np.max(all_vertices)
    bins_vert = np.linspace(min_vert, max_vert, 30) 

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    ax1.hist(results1['vertices'], bins=bins_vert, alpha=0.7, label=f'ℓ = {lVal1}')
    ax1.set_title(f'Vertices for ℓ = {lVal1}')
    ax1.set_xlabel('Number of Vertices')
    ax1.set_ylabel('Number of Paths')
    ax1.legend()
    
    
    ax2.hist(results2['vertices'], bins=bins_vert, alpha=0.7, label=f'ℓ = {lVal2}', color='orange')
    ax2.set_title(f'Vertices for ℓ = {lVal2}')
    ax2.set_xlabel('Number of Vertices')
    ax2.legend()
    
    fig.suptitle('Histogram of Vertices in Tree')
    plt.show() 


if __name__ == "__main__":
    
    numTrials = 100
    
    print("--- Generating Example Figure for ℓ = 25 ---")
    
    runExperiment(lValue=25, seed=time.time(), doVisualize=True) 
    
    print("--- Generating Example Figure for ℓ = 4 ---")
    
    runExperiment(lValue=4, seed=time.time() + 1, doVisualize=True) 

    print(f"\n--- Running {numTrials} Trials for ℓ = 25 ---")
    results25, success25 = runAllTrials(lValue=25, numTrials=numTrials)
    print(f"Success rate: {success25}/{numTrials}")

    print(f"\n--- Running {numTrials} Trials for ℓ = 4 ---")
    results4, success4 = runAllTrials(lValue=4, numTrials=numTrials)
    print(f"Success rate: {success4}/{numTrials}")

    print("\n\n--- iii. Statistical Results ---")
    
    
    medianIter25 = np.median(results25['iterations']) if results25['iterations'] else "N/A"
    medianVert25 = np.median(results25['vertices']) if results25['vertices'] else "N/A"
    medianLen25 = np.median(results25['lengths']) if results25['lengths'] else "N/A"
    
    if success4 > 0:
        medianIter4 = np.median(results4['iterations']) if results4['iterations'] else "N/A"
        medianVert4 = np.median(results4['vertices']) if results4['vertices'] else "N/A"
        medianLen4 = np.median(results4['lengths']) if results4['lengths'] else "N/A"
    else:
        medianIter4 = medianVert4 = medianLen4 = "N/A (0 successes)"

    print("\n| Statistic | World (ℓ = 25) | World (ℓ = 4) |")
    print("|:---|:---|:---|")
    print(f"| Trials (Successful) | {success25} | {success4} |")
    
    print(f"| Median Iterations | {medianIter25 if isinstance(medianIter25, str) else f'{medianIter25:.0f}'} | {medianIter4 if isinstance(medianIter4, str) else f'{medianIter4:.0f}'} |")
    print(f"| Median Vertices | {medianVert25 if isinstance(medianVert25, str) else f'{medianVert25:.0f}'} | {medianVert4 if isinstance(medianVert4, str) else f'{medianVert4:.0f}'} |")
    print(f"| Median Path Length | {medianLen25 if isinstance(medianLen25, str) else f'{medianLen25:.2f}'} | {medianLen4 if isinstance(medianLen4, str) else f'{medianLen4:.2f}'} |")


    print("\n\n--- ii. Generating Histograms ---")
    if success25 > 0 and success4 > 0:
        plotCharts(results25, results4, lVal1=25, lVal2=4)
    else:
        print("Skipping plots due to 0 successes in one of the worlds.")

    print("\n--- Analysis Complete ---")