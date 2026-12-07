"""Published GNN operators adapted to one common, private observed prefix.

These are architecture/protocol adaptations, never claimed original-score
reproductions. The input-view and objective deviations are in docs/baselines.rst.
No generic locally invented control is named after a published method.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .model import segment_mean,segment_sum,edge_softmax


PUBLISHED={'egraphsage_adapted','eresgat_adapted','negat_supervised_adapted','ne_gconv_flowview_adapted'}


class EGraphSAGE(nn.Module):
    """Lo et al.: mean neighbor-node/edge messages; two endpoint classifier."""
    def __init__(self,features,classes,width,heads,dropout):
        super().__init__();self.features=features;self.dropout=dropout
        self.messages=nn.ModuleList([nn.Linear(2*features,width),nn.Linear(width+features,width)])
        self.updates=nn.ModuleList([nn.Linear(features+width,width),nn.Linear(2*width,width)])
        self.classifier=nn.Linear(2*width,classes)

    def forward(self,b):
        x=b['x'];h=x.new_ones((b['host_count'],self.features));edge=x.index_select(0,b['comm_event'])
        for depth,(message,update) in enumerate(zip(self.messages,self.updates)):
            if depth:h=F.dropout(h,self.dropout,self.training)
            m=message(torch.cat([h.index_select(0,b['comm_src']),edge],-1))
            h=F.relu(update(torch.cat([h,segment_mean(m,b['comm_dst'],len(h))],-1)))
        return {'logits':self.classifier(torch.cat([h.index_select(0,b['source']),h.index_select(0,b['destination'])],-1))}


class AdditiveLineAttention(nn.Module):
    def __init__(self,inputs,width,heads,dropout,activate):
        super().__init__();self.width=width;self.heads=heads;self.dropout=dropout;self.activate=activate
        self.project=nn.Linear(inputs,width,bias=False)
        self.left=nn.Parameter(torch.empty(heads,width//heads));self.right=nn.Parameter(torch.empty(heads,width//heads));self.bias=nn.Parameter(torch.zeros(width))
        nn.init.xavier_uniform_(self.left);nn.init.xavier_uniform_(self.right)

    def forward(self,x,sender,receiver):
        v=self.project(F.dropout(x,self.dropout,self.training)).view(len(x),self.heads,-1)
        score=F.leaky_relu((v.index_select(0,receiver)*self.left).sum(-1)+(v.index_select(0,sender)*self.right).sum(-1),negative_slope=.2)
        weight=F.dropout(edge_softmax(score,receiver,len(x)),self.dropout,self.training)
        h=segment_sum(weight[:,:,None]*v.index_select(0,sender),receiver,len(x)).reshape(len(x),self.width)+self.bias
        return F.elu(h) if self.activate else h

    def dense(self,x,mask):
        batch,n,_=x.shape
        v=self.project(F.dropout(x,self.dropout,self.training)).view(batch,n,self.heads,-1)
        left=(v*self.left).sum(-1).transpose(1,2);right=(v*self.right).sum(-1).transpose(1,2)
        scores=F.leaky_relu(left[:,:,:,None]+right[:,:,None,:],negative_slope=.2)
        weights=F.dropout(scores.masked_fill(~mask[:,None],-torch.inf).softmax(-1),self.dropout,self.training)
        h=torch.matmul(weights,v.transpose(1,2)).transpose(1,2).reshape(batch,n,self.width)+self.bias
        return F.elu(h) if self.activate else h


class EResGAT(nn.Module):
    """Chang/Branco: line-graph GAT with original flow-feature residuals."""
    def __init__(self,features,classes,width,heads,dropout):
        super().__init__();self.first=AdditiveLineAttention(features,width,heads,dropout,True)
        self.second=AdditiveLineAttention(features+width,width,1,dropout,False);self.classifier=nn.Linear(features+width,classes)

    def forward(self,b):
        if 'line_dense_mask' in b:
            index=b['line_dense_index'];batch,n=index.shape;x=b['x'].index_select(0,index.reshape(-1)).view(batch,n,-1)
            h=self.first.dense(x,b['line_dense_mask']);h=self.second.dense(torch.cat([h,x],-1),b['line_dense_mask'])
            query=b['line_dense_query'][:,None,None].expand(-1,1,self.second.width)
            z=h.gather(1,query).squeeze(1)
            return {'logits':self.classifier(torch.cat([z,b['x'].index_select(0,b['query'])],-1))}
        x=b['x'];h=self.first(x,b['line_send'],b['line_recv'])
        h=self.second(torch.cat([h,x],-1),b['line_send'],b['line_recv'])
        return {'logits':self.classifier(torch.cat([h[b['query']],x[b['query']]],-1))}


class NEGAT(nn.Module):
    """Xu et al. author encoder: one edge-conditioned GAT, averaged heads.

Only the published NEGAT ENCODER is the supervised comparator. This does not
claim to reproduce the separate NEGSC optimal-transport contrastive learner.
"""
    def __init__(self,features,classes,width,heads,dropout):
        super().__init__();self.features=features;self.width=width
        self.message=nn.ModuleList([nn.Linear(3*features,width) for _ in range(heads)])
        self.attention=nn.ModuleList([nn.Linear(3*features,2*width) for _ in range(heads)])
        self.vector=nn.Parameter(torch.empty(heads,2*width,1))
        for layer in self.attention:nn.init.xavier_normal_(layer.weight,gain=2**.5)
        for vector in self.vector:nn.init.xavier_normal_(vector,gain=2**.5)
        self.classifier=nn.Linear(2*width,classes)

    def forward(self,b):
        x=b['x'];node=x.new_ones((b['host_count'],self.features))
        triplet=torch.cat([node.index_select(0,b['comm_src']),node.index_select(0,b['comm_dst']),x.index_select(0,b['comm_event'])],-1);states=[]
        for head,(message,attention) in enumerate(zip(self.message,self.attention)):
            score=F.leaky_relu(attention(triplet)@self.vector[head],negative_slope=.01)
            alpha=edge_softmax(score,b['comm_dst'],len(node))
            states.append(F.relu(segment_sum(alpha*message(triplet),b['comm_dst'],len(node))))
        h=torch.stack(states).mean(0)
        return {'logits':self.classifier(torch.cat([h.index_select(0,b['source']),h.index_select(0,b['destination'])],-1))}


class NEGConvFlowView(nn.Module):
    """Altaf et al. Eq.5 multiplicative node/edge aggregation, Eq.6 depth sum.

The common flow-view replaces unavailable packet-content node data by means
of the same available flow fields; learned projections align unequal widths.
These explicit changes require the flowview_adapted suffix.
"""
    def __init__(self,features,classes,width,heads,dropout):
        super().__init__();self.dropout=dropout
        self.node=nn.Linear(features,width);self.edge=nn.Linear(features,width)
        self.first=nn.Linear(width,width);self.second=nn.Linear(width,width)
        self.classifier=nn.Linear(2*width,classes)

    def forward(self,b):
        edge=b['x'].index_select(0,b['comm_event'])
        h=self.node(segment_mean(edge,b['comm_dst'],b['host_count']));e=self.edge(edge)
        # Include central-node contribution explicitly, without fabricating a
        # packet content vector or a dense graph-wide pre-split aggregate.
        def aggregate(v):return v+segment_sum(e*v.index_select(0,b['comm_src']),b['comm_dst'],len(v))
        one=F.relu(F.dropout(self.first(aggregate(h)),self.dropout,self.training))
        two=F.relu(self.second(aggregate(one)))
        h=one+two
        return {'logits':self.classifier(torch.cat([h.index_select(0,b['source']),h.index_select(0,b['destination'])],-1))}


def create(name,features,classes,width=64,heads=4,dropout=.1):
    constructors={'egraphsage_adapted':EGraphSAGE,'eresgat_adapted':EResGAT,
      'negat_supervised_adapted':NEGAT,'ne_gconv_flowview_adapted':NEGConvFlowView}
    return constructors[name](features,classes,width,heads,dropout)
